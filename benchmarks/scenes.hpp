#pragma once
// Pure C++17 scene generators, topology/collision-filter builder, and NPZ loaders
// covering all 15 NeDO benchmark scenes (10 cloth + 5 volumetric tet).

#include "npz_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bench {

struct V3 {
    double x = 0, y = 0, z = 0;
    V3 operator+(const V3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    V3 operator-(const V3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    V3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
inline double vdot(const V3& a, const V3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline V3 vcross(const V3& a, const V3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline double vnorm(const V3& a) { return std::sqrt(vdot(a, a)); }
inline V3 vunit(const V3& a) { double l = vnorm(a); return (l > 1e-15) ? (a * (1.0 / l)) : V3{0, 0, 0}; }

struct SceneData {
    std::string name;
    bool is_tet = false;

    // Mesh & initial state
    int V = 0, F = 0, E = 0, H = 0, T = 0;
    std::vector<float> rest;        // 3*V
    std::vector<float> init_pos;    // 3*V
    std::vector<float> init_vel;    // 3*V
    std::vector<float> mass;        // V
    std::vector<uint8_t> pinned;    // V

    std::vector<int32_t> faces;     // 3*F
    std::vector<float> dm_inv;      // 4*F
    std::vector<float> face_area;   // F
    std::vector<int32_t> hinges;    // 4*H
    std::vector<float> bend_weight; // H
    std::vector<int32_t> edges;     // 2*E
    std::vector<float> rest_elen;   // E

    // Collision filter CSRs (sorted columns per row)
    std::vector<int32_t> vt_fo, vt_ft;
    std::vector<int32_t> ee_fo, ee_ft;

    // Volumetric tet data (when is_tet == true)
    std::vector<int32_t> tets;        // 4*T
    std::vector<float> tet_dm_inv;    // 9*T (row-major 3x3)
    std::vector<float> tet_vol_scaled;// T
    float tet_mu = 0.0f, tet_lam = 0.0f;
    int predictor_gravity = 0;

    // Stitches & moving attachments
    std::vector<int32_t> stitch_idx;  // 3*n_st
    std::vector<float> stitch_ratio;  // n_st
    float stitch_stiffness = 1000.0f;
    std::vector<int32_t> attach_ids;  // n_at
    std::vector<float> attach_init;   // 3*n_at
    std::vector<float> attach_seq;    // n_steps * 3 * n_at (optional)
    float attach_stiffness = 0.0f;    // Matches NeDO default (0 unless scene YAML sets it)

    // Moving pins (e.g. twist)
    int n_pins = 0;
    std::vector<float> pin_seq;       // n_steps * 3 * n_pins (optional)

    // Body collider (split into connected components)
    int n_bverts = 0, n_bcomps = 0;
    std::vector<int32_t> comp_f_off;  // n_bcomps + 1
    std::vector<int32_t> comp_faces;  // 3 * total_bfaces
    std::vector<float> init_body;     // 3 * n_bverts
    std::vector<float> body_seq;      // (n_steps + 1) * 3 * n_bverts (optional)

    // Physics / solver config
    float dt = 1.0f / 300.0f;
    float gravity = 9.81f;
    float damping_rate = 0.0f;
    float tri_ke = 10.0f, tri_ka = 20.0f, edge_ke = 0.001f;
    float body_radius = 0.002f, body_stiffness = 1000.0f, body_friction = 0.6f;
    float cloth_radius = 0.002f, cloth_stiffness = 1000.0f, cloth_friction = 0.6f;
    float friction_eps = 0.01f;
    float query_radius = 0.02f, dat_gamma = 0.85f, edge_eps = 1e-5f;
    float rest_exclusion_radius = 0.0f;
    int filter_rings = 2;
    int use_dat = 1;
    int default_iters = 6;
    int nedo_iters = 15;
    int save_stride = 10;
    int total_substeps = 600;
    float max_vert_disp = 0.0f;
};

// =========================================================================
// Geometry & Topology Helpers (Exact match to NeDO ModelBuilder / TetModelBuilder)
// =========================================================================

inline uint64_t edge_key(int32_t a, int32_t b) {
    int32_t lo = std::min(a, b), hi = std::max(a, b);
    return (uint64_t(uint32_t(lo)) << 32) | uint64_t(uint32_t(hi));
}

inline void split_body_components(
    const std::vector<int32_t>& raw_faces, int n_bverts,
    int& n_comps, std::vector<int32_t>& comp_f_off, std::vector<int32_t>& comp_faces
) {
    int nf = (int)raw_faces.size() / 3;
    if (nf == 0 || n_bverts == 0) {
        n_comps = 0; comp_f_off = {0}; comp_faces.clear();
        return;
    }
    std::vector<int32_t> parent(n_bverts);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](int x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](int a, int b) {
        a = find(a); b = find(b);
        if (a != b) parent[a] = b;
    };
    for (int f = 0; f < nf; ++f) {
        int a = raw_faces[3*f], b = raw_faces[3*f+1], c = raw_faces[3*f+2];
        unite(a, b); unite(b, c);
    }
    std::unordered_map<int, int> root_to_cid;
    std::vector<std::vector<int32_t>> groups;
    for (int f = 0; f < nf; ++f) {
        int r = find(raw_faces[3*f]);
        auto it = root_to_cid.find(r);
        int cid;
        if (it == root_to_cid.end()) {
            cid = (int)groups.size();
            root_to_cid[r] = cid;
            groups.emplace_back();
        } else {
            cid = it->second;
        }
        groups[cid].push_back(raw_faces[3*f]);
        groups[cid].push_back(raw_faces[3*f+1]);
        groups[cid].push_back(raw_faces[3*f+2]);
    }
    n_comps = (int)groups.size();
    comp_f_off.clear(); comp_f_off.push_back(0);
    comp_faces.clear();
    for (const auto& g : groups) {
        comp_faces.insert(comp_faces.end(), g.begin(), g.end());
        comp_f_off.push_back((int32_t)(comp_faces.size() / 3));
    }
}

inline void build_contact_filters(
    int V, const std::vector<int32_t>& faces, const std::vector<int32_t>& edges,
    int rings,
    const std::vector<int32_t>& st_idx, const std::vector<float>& st_rat,
    std::vector<int32_t>& vt_fo, std::vector<int32_t>& vt_ft,
    std::vector<int32_t>& ee_fo, std::vector<int32_t>& ee_ft
) {
    int F = (int)faces.size() / 3;
    int E = (int)edges.size() / 2;

    // Group stitch-merged endpoint vertices (ratio == 0 or ratio == 1)
    std::vector<int32_t> group(V);
    std::iota(group.begin(), group.end(), 0);
    auto find_g = [&](int x) {
        while (group[x] != x) { group[x] = group[group[x]]; x = group[x]; }
        return x;
    };
    int n_st = (int)st_rat.size();
    for (int s = 0; s < n_st; ++s) {
        if (st_rat[s] == 0.0f || st_rat[s] == 1.0f) {
            int a = find_g(st_idx[3*s]);
            int b = find_g(st_rat[s] == 0.0f ? st_idx[3*s+1] : st_idx[3*s+2]);
            if (a != b) group[a] = b;
        }
    }
    for (int i = 0; i < V; ++i) group[i] = find_g(i);

    std::unordered_map<uint64_t, std::vector<int32_t>> inserted;
    for (int s = 0; s < n_st; ++s) {
        if (st_rat[s] > 0.0f && st_rat[s] < 1.0f) {
            int gi = group[st_idx[3*s]];
            int gj = group[st_idx[3*s+1]];
            int gk = group[st_idx[3*s+2]];
            inserted[edge_key(gj, gk)].push_back(gi);
        }
    }

    // Per-edge and per-face vertex sets (in group IDs) + 1-ring adjacency
    std::vector<std::vector<int32_t>> adj(V), v_to_f(V), v_to_e(V);
    std::vector<std::vector<int32_t>> e_verts(E);

    for (int e = 0; e < E; ++e) {
        int ga = group[edges[2*e]], gb = group[edges[2*e+1]];
        auto& ev = e_verts[e];
        ev.push_back(ga);
        if (gb != ga) ev.push_back(gb);
        auto it = inserted.find(edge_key(ga, gb));
        if (it != inserted.end()) {
            for (int gv : it->second) ev.push_back(gv);
        }
        std::sort(ev.begin(), ev.end());
        ev.erase(std::unique(ev.begin(), ev.end()), ev.end());
        for (int u : ev) {
            v_to_e[u].push_back(e);
            for (int w : ev) if (w != u) adj[u].push_back(w);
        }
    }
    for (int f = 0; f < F; ++f) {
        int ga = group[faces[3*f]], gb = group[faces[3*f+1]], gc = group[faces[3*f+2]];
        std::vector<int32_t> fv = {ga, gb, gc};
        for (auto pr : {std::pair<int,int>{ga,gb}, {gb,gc}, {gc,ga}}) {
            auto it = inserted.find(edge_key(pr.first, pr.second));
            if (it != inserted.end()) {
                for (int gv : it->second) fv.push_back(gv);
            }
        }
        std::sort(fv.begin(), fv.end());
        fv.erase(std::unique(fv.begin(), fv.end()), fv.end());
        for (int u : fv) v_to_f[u].push_back(f);
    }
    for (int i = 0; i < V; ++i) {
        std::sort(adj[i].begin(), adj[i].end());
        adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
    }

    // Compute (rings - 1)-hop neighborhood per active group vertex
    int hops = std::max(0, rings - 1);
    std::vector<std::vector<int32_t>> near(V);
    std::vector<int32_t> visited(V, -1);
    std::vector<int32_t> frontier, next_f;
    for (int v = 0; v < V; ++v) {
        if (group[v] != v) continue;
        visited[v] = v;
        near[v].push_back(v);
        frontier.clear(); frontier.push_back(v);
        for (int h = 0; h < hops; ++h) {
            next_f.clear();
            for (int u : frontier) {
                for (int w : adj[u]) {
                    if (visited[w] != v) {
                        visited[w] = v;
                        near[v].push_back(w);
                        next_f.push_back(w);
                    }
                }
            }
            frontier.swap(next_f);
        }
    }

    // Build VT CSR (row v -> sorted excluded faces)
    vt_fo.assign(V + 1, 0);
    vt_ft.clear();
    std::vector<int32_t> row_buf;
    for (int v = 0; v < V; ++v) {
        row_buf.clear();
        int gv = group[v];
        for (int u : near[gv]) {
            for (int f : v_to_f[u]) row_buf.push_back(f);
        }
        std::sort(row_buf.begin(), row_buf.end());
        row_buf.erase(std::unique(row_buf.begin(), row_buf.end()), row_buf.end());
        vt_ft.insert(vt_ft.end(), row_buf.begin(), row_buf.end());
        vt_fo[v + 1] = (int32_t)vt_ft.size();
    }

    // Build EE CSR (row e_lo -> sorted excluded e_hi > e_lo, matching csr_contains_dev(e_lo, e_hi))
    ee_fo.assign(E + 1, 0);
    ee_ft.clear();
    for (int e = 0; e < E; ++e) {
        row_buf.clear();
        for (int u : e_verts[e]) {
            for (int w : near[u]) {
                for (int oe : v_to_e[w]) {
                    if (oe > e) row_buf.push_back(oe);
                }
            }
        }
        std::sort(row_buf.begin(), row_buf.end());
        row_buf.erase(std::unique(row_buf.begin(), row_buf.end()), row_buf.end());
        ee_ft.insert(ee_ft.end(), row_buf.begin(), row_buf.end());
        ee_fo[e + 1] = (int32_t)ee_ft.size();
    }
}

inline double host_point_tri_dist_sq(const V3& p, const V3& a, const V3& b, const V3& c) {
    V3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = vdot(ab, ap), d2 = vdot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return vdot(ap, ap);
    V3 bp = p - b;
    double d3 = vdot(ab, bp), d4 = vdot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return vdot(bp, bp);
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        double v = d1 / (d1 - d3);
        V3 q = a + ab * v;
        return vdot(p - q, p - q);
    }
    V3 cp = p - c;
    double d5 = vdot(ab, cp), d6 = vdot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return vdot(cp, cp);
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        double w = d2 / (d2 - d6);
        V3 q = a + ac * w;
        return vdot(p - q, p - q);
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        V3 q = b + (c - b) * w;
        return vdot(p - q, p - q);
    }
    double denom = 1.0 / (va + vb + vc);
    double v = vb * denom, w = vc * denom;
    V3 q = a + ab * v + ac * w;
    return vdot(p - q, p - q);
}

inline double host_seg_seg_dist_sq(const V3& p1, const V3& q1, const V3& p2, const V3& q2) {
    V3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    double a = vdot(d1, d1), e = vdot(d2, d2), f = vdot(d2, r);
    double s = 0.0, t = 0.0;
    if (a <= 1e-18 && e <= 1e-18) return vdot(r, r);
    if (a <= 1e-18) {
        t = std::clamp(f / e, 0.0, 1.0);
    } else {
        double c = vdot(d1, r);
        if (e <= 1e-18) {
            s = std::clamp(-c / a, 0.0, 1.0);
        } else {
            double b = vdot(d1, d2);
            double denom = a * e - b * b;
            s = (denom != 0.0) ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
            t = (b * s + f) / e;
            if (t < 0.0) { t = 0.0; s = std::clamp(-c / a, 0.0, 1.0); }
            else if (t > 1.0) { t = 1.0; s = std::clamp((b - c) / a, 0.0, 1.0); }
        }
    }
    V3 diff = (p1 + d1 * s) - (p2 + d2 * t);
    return vdot(diff, diff);
}

inline void add_rest_exclusions(
    int V, const std::vector<float>& rest,
    const std::vector<int32_t>& faces, const std::vector<int32_t>& edges,
    float radius,
    std::vector<int32_t>& vt_fo, std::vector<int32_t>& vt_ft,
    std::vector<int32_t>& ee_fo, std::vector<int32_t>& ee_ft
) {
    if (radius <= 0.0f) return;
    int F = (int)faces.size() / 3;
    int E = (int)edges.size() / 2;
    if (F == 0 || E == 0) return;

    auto get_r = [&](int i) -> V3 { return {rest[3*i], rest[3*i+1], rest[3*i+2]}; };
    double r = (double)radius;
    double r2 = r * r;

    double sum_el = 0.0;
    for (int e = 0; e < E; ++e) sum_el += vnorm(get_r(edges[2*e+1]) - get_r(edges[2*e]));
    double cell = std::max(r, (E > 0 ? sum_el / E : r) * 1.5);
    double inv_cell = 1.0 / cell;

    auto cell_key = [](int ix, int iy, int iz) -> uint64_t {
        uint64_t ux = (uint64_t)(uint32_t)(ix + (1 << 20)) & 0x1FFFFFu;
        uint64_t uy = (uint64_t)(uint32_t)(iy + (1 << 20)) & 0x1FFFFFu;
        uint64_t uz = (uint64_t)(uint32_t)(iz + (1 << 20)) & 0x1FFFFFu;
        return (ux << 42) | (uy << 21) | uz;
    };

    std::vector<std::vector<int32_t>> vt_rows(V), ee_rows(E);
    for (int v = 0; v < V; ++v) vt_rows[v].assign(vt_ft.begin() + vt_fo[v], vt_ft.begin() + vt_fo[v + 1]);
    for (int e = 0; e < E; ++e) ee_rows[e].assign(ee_ft.begin() + ee_fo[e], ee_ft.begin() + ee_fo[e + 1]);

    // 1) VT rest exclusions (surface vertices only)
    std::vector<uint8_t> is_surf(V, 0);
    std::unordered_map<uint64_t, std::vector<int32_t>> fgrid;
    fgrid.reserve((size_t)F * 4);
    for (int f = 0; f < F; ++f) {
        int i0 = faces[3*f], i1 = faces[3*f+1], i2 = faces[3*f+2];
        is_surf[i0] = is_surf[i1] = is_surf[i2] = 1;
        V3 a = get_r(i0), b = get_r(i1), c = get_r(i2);
        int x0 = (int)std::floor((std::min({a.x, b.x, c.x}) - r) * inv_cell);
        int x1 = (int)std::floor((std::max({a.x, b.x, c.x}) + r) * inv_cell);
        int y0 = (int)std::floor((std::min({a.y, b.y, c.y}) - r) * inv_cell);
        int y1 = (int)std::floor((std::max({a.y, b.y, c.y}) + r) * inv_cell);
        int z0 = (int)std::floor((std::min({a.z, b.z, c.z}) - r) * inv_cell);
        int z1 = (int)std::floor((std::max({a.z, b.z, c.z}) + r) * inv_cell);
        for (int iz = z0; iz <= z1; ++iz)
            for (int iy = y0; iy <= y1; ++iy)
                for (int ix = x0; ix <= x1; ++ix)
                    fgrid[cell_key(ix, iy, iz)].push_back(f);
    }
    for (int v = 0; v < V; ++v) {
        if (!is_surf[v]) continue;
        V3 pv = get_r(v);
        int ix = (int)std::floor(pv.x * inv_cell);
        int iy = (int)std::floor(pv.y * inv_cell);
        int iz = (int)std::floor(pv.z * inv_cell);
        auto it = fgrid.find(cell_key(ix, iy, iz));
        if (it == fgrid.end()) continue;
        auto& row = vt_rows[v];
        for (int f : it->second) {
            int i0 = faces[3*f], i1 = faces[3*f+1], i2 = faces[3*f+2];
            if (v == i0 || v == i1 || v == i2) continue;
            if (host_point_tri_dist_sq(pv, get_r(i0), get_r(i1), get_r(i2)) < r2) {
                row.push_back(f);
            }
        }
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    // 2) EE rest exclusions
    std::unordered_map<uint64_t, std::vector<int32_t>> egrid;
    egrid.reserve((size_t)E * 4);
    for (int e = 0; e < E; ++e) {
        V3 a = get_r(edges[2*e]), b = get_r(edges[2*e+1]);
        int x0 = (int)std::floor((std::min(a.x, b.x) - r) * inv_cell);
        int x1 = (int)std::floor((std::max(a.x, b.x) + r) * inv_cell);
        int y0 = (int)std::floor((std::min(a.y, b.y) - r) * inv_cell);
        int y1 = (int)std::floor((std::max(a.y, b.y) + r) * inv_cell);
        int z0 = (int)std::floor((std::min(a.z, b.z) - r) * inv_cell);
        int z1 = (int)std::floor((std::max(a.z, b.z) + r) * inv_cell);
        for (int iz = z0; iz <= z1; ++iz)
            for (int iy = y0; iy <= y1; ++iy)
                for (int ix = x0; ix <= x1; ++ix)
                    egrid[cell_key(ix, iy, iz)].push_back(e);
    }
    for (const auto& kv : egrid) {
        const auto& bucket = kv.second;
        size_t m = bucket.size();
        for (size_t i = 0; i < m; ++i) {
            int ea = bucket[i];
            int a0 = edges[2*ea], a1 = edges[2*ea+1];
            V3 pa0 = get_r(a0), pa1 = get_r(a1);
            for (size_t j = i + 1; j < m; ++j) {
                int eb = bucket[j];
                int b0 = edges[2*eb], b1 = edges[2*eb+1];
                if (a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1) continue;
                if (host_seg_seg_dist_sq(pa0, pa1, get_r(b0), get_r(b1)) < r2) {
                    int lo = std::min(ea, eb), hi = std::max(ea, eb);
                    ee_rows[lo].push_back(hi);
                }
            }
        }
    }
    for (int e = 0; e < E; ++e) {
        auto& row = ee_rows[e];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }

    vt_fo.assign(V + 1, 0); vt_ft.clear();
    for (int v = 0; v < V; ++v) {
        vt_ft.insert(vt_ft.end(), vt_rows[v].begin(), vt_rows[v].end());
        vt_fo[v + 1] = (int32_t)vt_ft.size();
    }
    ee_fo.assign(E + 1, 0); ee_ft.clear();
    for (int e = 0; e < E; ++e) {
        ee_ft.insert(ee_ft.end(), ee_rows[e].begin(), ee_rows[e].end());
        ee_fo[e + 1] = (int32_t)ee_ft.size();
    }
}

inline uint32_t morton_part1by2(uint32_t x) {
    x &= 0x3FFu;
    x = (x | (x << 16)) & 0x030000FFu;
    x = (x | (x <<  8)) & 0x0300F00Fu;
    x = (x | (x <<  4)) & 0x030C30C3u;
    x = (x | (x <<  2)) & 0x09249249u;
    return x;
}

inline void morton_reorder_scene(SceneData& s) {
    int V = (int)s.rest.size() / 3;
    if (V <= 1) return;
    for (uint8_t p : s.pinned) if (p) return;

    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    for (int i = 0; i < V; ++i)
        for (int d = 0; d < 3; ++d) {
            lo[d] = std::min(lo[d], s.rest[3*i + d]);
            hi[d] = std::max(hi[d], s.rest[3*i + d]);
        }
    float inv[3];
    for (int d = 0; d < 3; ++d) inv[d] = 1023.0f / std::max(hi[d] - lo[d], 1e-6f);

    std::vector<std::pair<uint32_t, int32_t>> order(V);
    for (int i = 0; i < V; ++i) {
        uint32_t ix = (uint32_t)std::clamp((s.rest[3*i+0] - lo[0]) * inv[0], 0.0f, 1023.0f);
        uint32_t iy = (uint32_t)std::clamp((s.rest[3*i+1] - lo[1]) * inv[1], 0.0f, 1023.0f);
        uint32_t iz = (uint32_t)std::clamp((s.rest[3*i+2] - lo[2]) * inv[2], 0.0f, 1023.0f);
        uint32_t code = (morton_part1by2(ix) << 2) | (morton_part1by2(iy) << 1) | morton_part1by2(iz);
        order[i] = {code, i};
    }
    std::stable_sort(order.begin(), order.end());

    std::vector<int32_t> inv_perm(V);
    for (int ni = 0; ni < V; ++ni) inv_perm[order[ni].second] = ni;

    auto perm_vec3 = [&](std::vector<float>& arr) {
        if ((int)arr.size() != 3 * V) return;
        std::vector<float> tmp(3 * V);
        for (int ni = 0; ni < V; ++ni) {
            int oi = order[ni].second;
            tmp[3*ni+0] = arr[3*oi+0]; tmp[3*ni+1] = arr[3*oi+1]; tmp[3*ni+2] = arr[3*oi+2];
        }
        arr.swap(tmp);
    };
    perm_vec3(s.rest);
    perm_vec3(s.init_pos);
    perm_vec3(s.init_vel);

    for (int32_t& id : s.faces) id = inv_perm[id];
    for (int32_t& id : s.tets) id = inv_perm[id];
    for (int32_t& id : s.stitch_idx) id = inv_perm[id];
    for (int32_t& id : s.attach_ids) id = inv_perm[id];

    if (!s.tets.empty()) {
        int T = (int)s.tets.size() / 4;
        std::vector<std::pair<int32_t, int32_t>> tord(T);
        for (int t = 0; t < T; ++t) {
            int32_t mn = std::min({s.tets[4*t], s.tets[4*t+1], s.tets[4*t+2], s.tets[4*t+3]});
            tord[t] = {mn, t};
        }
        std::stable_sort(tord.begin(), tord.end());
        std::vector<int32_t> nt(4 * T);
        for (int nt_i = 0; nt_i < T; ++nt_i) {
            int ot = tord[nt_i].second;
            for (int k = 0; k < 4; ++k) nt[4*nt_i + k] = s.tets[4*ot + k];
        }
        s.tets.swap(nt);
    } else if (!s.faces.empty()) {
        int F = (int)s.faces.size() / 3;
        std::vector<std::pair<int32_t, int32_t>> ford(F);
        for (int f = 0; f < F; ++f) {
            int32_t mn = std::min({s.faces[3*f], s.faces[3*f+1], s.faces[3*f+2]});
            ford[f] = {mn, f};
        }
        std::stable_sort(ford.begin(), ford.end());
        std::vector<int32_t> nf(3 * F);
        for (int nf_i = 0; nf_i < F; ++nf_i) {
            int of = ford[nf_i].second;
            for (int k = 0; k < 3; ++k) nf[3*nf_i + k] = s.faces[3*of + k];
        }
        s.faces.swap(nf);
    }
}

inline void finalize_cloth_model(SceneData& s, float density) {
    morton_reorder_scene(s);
    s.V = (int)s.rest.size() / 3;
    s.F = (int)s.faces.size() / 3;
    s.is_tet = false;
    s.mass.assign(s.V, 0.0f);
    s.dm_inv.assign(4 * s.F, 0.0f);
    s.face_area.assign(s.F, 0.0f);
    if ((int)s.pinned.size() != s.V) s.pinned.assign(s.V, 0);
    if ((int)s.init_vel.size() != 3 * s.V) s.init_vel.assign(3 * s.V, 0.0f);

    auto get_r = [&](int i) -> V3 { return {s.rest[3*i], s.rest[3*i+1], s.rest[3*i+2]}; };

    // Faces: area, dm_inv, vertex mass, unique edges & hinges
    std::map<uint64_t, std::vector<std::pair<int32_t, int32_t>>> edge_faces; // key -> [(face, opp_vert)]
    for (int f = 0; f < s.F; ++f) {
        int i0 = s.faces[3*f], i1 = s.faces[3*f+1], i2 = s.faces[3*f+2];
        V3 p0 = get_r(i0), p1 = get_r(i1), p2 = get_r(i2);
        V3 first = p1 - p0, second = p2 - p0;
        V3 cr = vcross(first, second);
        double area = 0.5 * vnorm(cr);
        s.face_area[f] = (float)area;
        double m3 = area * density / 3.0;
        s.mass[i0] += (float)m3; s.mass[i1] += (float)m3; s.mass[i2] += (float)m3;

        V3 b0 = vunit(first);
        V3 b1 = vunit(vcross(vunit(cr), b0));
        double d00 = vdot(b0, first), d01 = vdot(b0, second);
        double d10 = vdot(b1, first), d11 = vdot(b1, second);
        double det = d00 * d11 - d01 * d10;
        double inv = (std::abs(det) > 1e-20) ? (1.0 / det) : 0.0;
        s.dm_inv[4*f + 0] = (float)( d11 * inv);
        s.dm_inv[4*f + 1] = (float)(-d01 * inv);
        s.dm_inv[4*f + 2] = (float)(-d10 * inv);
        s.dm_inv[4*f + 3] = (float)( d00 * inv);

        edge_faces[edge_key(i0, i1)].push_back({f, i2});
        edge_faces[edge_key(i1, i2)].push_back({f, i0});
        edge_faces[edge_key(i2, i0)].push_back({f, i1});
    }

    s.edges.clear(); s.rest_elen.clear();
    s.hinges.clear(); s.bend_weight.clear();
    for (const auto& kv : edge_faces) {
        int32_t e0 = int32_t(kv.first >> 32);
        int32_t e1 = int32_t(kv.first & 0xFFFFFFFFu);
        s.edges.push_back(e0); s.edges.push_back(e1);
        float el = (float)vnorm(get_r(e1) - get_r(e0));
        s.rest_elen.push_back(el);
        if (kv.second.size() == 2) {
            int32_t o0 = kv.second[0].second;
            int32_t o1 = kv.second[1].second;
            s.hinges.push_back(o0); s.hinges.push_back(o1);
            s.hinges.push_back(e0); s.hinges.push_back(e1);
            s.bend_weight.push_back(s.edge_ke * el);
        }
    }
    s.E = (int)s.edges.size() / 2;
    s.H = (int)s.hinges.size() / 4;

    if (s.use_dat) {
        std::vector<float> el_sorted = s.rest_elen;
        std::nth_element(el_sorted.begin(), el_sorted.begin() + el_sorted.size() / 2, el_sorted.end());
        float med = el_sorted.empty() ? 0.01f : el_sorted[el_sorted.size() / 2];
        s.max_vert_disp = std::max(2.0f * med, 0.02f);
    } else {
        s.max_vert_disp = 0.0f;
    }

    build_contact_filters(s.V, s.faces, s.edges, s.filter_rings, s.stitch_idx, s.stitch_ratio,
                          s.vt_fo, s.vt_ft, s.ee_fo, s.ee_ft);
    if (s.rest_exclusion_radius > 0.0f) {
        add_rest_exclusions(s.V, s.rest, s.faces, s.edges, s.rest_exclusion_radius,
                            s.vt_fo, s.vt_ft, s.ee_fo, s.ee_ft);
    }
}

inline void finalize_tet_model(
    SceneData& s, float density, float young, float poisson, bool lame_shift,
    const std::vector<float>& tet_density_opt = {},
    const std::vector<float>& tet_stiff_scale_opt = {}
) {
    if (tet_density_opt.empty() && tet_stiff_scale_opt.empty()) {
        morton_reorder_scene(s);
    }
    s.V = (int)s.rest.size() / 3;
    s.T = (int)s.tets.size() / 4;
    s.is_tet = true;
    s.tet_mu = young / (2.0f * (1.0f + poisson));
    float lam = young * poisson / ((1.0f + poisson) * (1.0f - 2.0f * poisson));
    s.tet_lam = lame_shift ? (lam + s.tet_mu) : lam;

    s.mass.assign(s.V, 0.0f);
    s.tet_dm_inv.assign(9 * s.T, 0.0f);
    s.tet_vol_scaled.assign(s.T, 0.0f);
    if ((int)s.pinned.size() != s.V) s.pinned.assign(s.V, 0);
    if ((int)s.init_vel.size() != 3 * s.V) s.init_vel.assign(3 * s.V, 0.0f);

    auto get_r = [&](int i) -> V3 { return {s.rest[3*i], s.rest[3*i+1], s.rest[3*i+2]}; };

    // Boundary faces (belong to exactly 1 tet)
    struct TriKey {
        int32_t a, b, c;
        bool operator<(const TriKey& o) const {
            if (a != o.a) return a < o.a;
            if (b != o.b) return b < o.b;
            return c < o.c;
        }
    };
    struct TriVal { int32_t i0, i1, i2; int count; };
    std::map<TriKey, TriVal> bfaces;
    static const int kTetFaces[4][3] = {{0, 2, 1}, {0, 3, 2}, {0, 1, 3}, {1, 2, 3}};

    for (int t = 0; t < s.T; ++t) {
        int id[4] = {s.tets[4*t], s.tets[4*t+1], s.tets[4*t+2], s.tets[4*t+3]};
        V3 p0 = get_r(id[0]);
        V3 e0 = get_r(id[1]) - p0, e1 = get_r(id[2]) - p0, e2 = get_r(id[3]) - p0;
        // Dm columns are e0, e1, e2
        double m[3][3] = {
            {e0.x, e1.x, e2.x},
            {e0.y, e1.y, e2.y},
            {e0.z, e1.z, e2.z}
        };
        double c00 = m[1][1]*m[2][2] - m[1][2]*m[2][1];
        double c01 = m[1][2]*m[2][0] - m[1][0]*m[2][2];
        double c02 = m[1][0]*m[2][1] - m[1][1]*m[2][0];
        double det = m[0][0]*c00 + m[0][1]*c01 + m[0][2]*c02;
        double vol = det / 6.0;
        double inv = 1.0 / det;
        // Dm^{-1} = adj(m) / det (row-major)
        double r00 = c00 * inv;
        double r01 = (m[0][2]*m[2][1] - m[0][1]*m[2][2]) * inv;
        double r02 = (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * inv;
        double r10 = c01 * inv;
        double r11 = (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * inv;
        double r12 = (m[0][2]*m[1][0] - m[0][0]*m[1][2]) * inv;
        double r20 = c02 * inv;
        double r21 = (m[0][1]*m[2][0] - m[0][0]*m[2][1]) * inv;
        double r22 = (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * inv;

        float* d = &s.tet_dm_inv[9*t];
        d[0]=(float)r00; d[1]=(float)r01; d[2]=(float)r02;
        d[3]=(float)r10; d[4]=(float)r11; d[5]=(float)r12;
        d[6]=(float)r20; d[7]=(float)r21; d[8]=(float)r22;

        float rho = tet_density_opt.empty() ? density : tet_density_opt[t];
        float sc  = tet_stiff_scale_opt.empty() ? 1.0f : tet_stiff_scale_opt[t];
        s.tet_vol_scaled[t] = (float)(vol * sc);
        float m4 = (float)(vol * rho * 0.25);
        for (int c = 0; c < 4; ++c) s.mass[id[c]] += m4;

        for (int lf = 0; lf < 4; ++lf) {
            int32_t a = id[kTetFaces[lf][0]], b = id[kTetFaces[lf][1]], c = id[kTetFaces[lf][2]];
            int32_t s3[3] = {a, b, c};
            std::sort(s3, s3 + 3);
            TriKey tk{s3[0], s3[1], s3[2]};
            auto it = bfaces.find(tk);
            if (it == bfaces.end()) bfaces[tk] = {a, b, c, 1};
            else it->second.count++;
        }
    }

    s.faces.clear();
    std::set<uint64_t> edge_set;
    for (const auto& kv : bfaces) {
        if (kv.second.count == 1) {
            int32_t a = kv.second.i0, b = kv.second.i1, c = kv.second.i2;
            s.faces.push_back(a); s.faces.push_back(b); s.faces.push_back(c);
            edge_set.insert(edge_key(a, b));
            edge_set.insert(edge_key(b, c));
            edge_set.insert(edge_key(c, a));
        }
    }
    s.F = (int)s.faces.size() / 3;
    s.dm_inv.assign(4 * s.F, 0.0f);
    s.face_area.assign(s.F, 0.0f);
    s.edges.clear(); s.rest_elen.clear();
    for (uint64_t k : edge_set) {
        int32_t e0 = int32_t(k >> 32), e1 = int32_t(k & 0xFFFFFFFFu);
        s.edges.push_back(e0); s.edges.push_back(e1);
        s.rest_elen.push_back((float)vnorm(get_r(e1) - get_r(e0)));
    }
    s.E = (int)s.edges.size() / 2;
    s.H = 0;
    s.hinges.clear(); s.bend_weight.clear();

    if (s.use_dat) {
        std::vector<float> el_sorted = s.rest_elen;
        std::nth_element(el_sorted.begin(), el_sorted.begin() + el_sorted.size() / 2, el_sorted.end());
        float med = el_sorted.empty() ? 0.01f : el_sorted[el_sorted.size() / 2];
        s.max_vert_disp = std::max(2.0f * med, 0.02f);
    } else {
        s.max_vert_disp = 0.0f;
    }

    build_contact_filters(s.V, s.faces, s.edges, s.filter_rings, {}, {},
                          s.vt_fo, s.vt_ft, s.ee_fo, s.ee_ft);
    if (s.rest_exclusion_radius > 0.0f) {
        add_rest_exclusions(s.V, s.rest, s.faces, s.edges, s.rest_exclusion_radius,
                            s.vt_fo, s.vt_ft, s.ee_fo, s.ee_ft);
    }
}

// =========================================================================
// Procedural Primitives (Icosphere + Subdivided Box)
// =========================================================================

inline void make_icosphere(int subdiv, double radius, std::vector<V3>& verts, std::vector<int32_t>& faces) {
    const double phi = (1.0 + std::sqrt(5.0)) * 0.5;
    verts = {
        {-1, phi, 0}, {1, phi, 0}, {-1, -phi, 0}, {1, -phi, 0},
        {0, -1, phi}, {0, 1, phi}, {0, -1, -phi}, {0, 1, -phi},
        {phi, 0, -1}, {phi, 0, 1}, {-phi, 0, -1}, {-phi, 0, 1}
    };
    for (auto& v : verts) v = vunit(v) * radius;
    faces = {
        0,11,5,  0,5,1,   0,1,7,   0,7,10,  0,10,11,
        1,5,9,   5,11,4,  11,10,2, 10,7,6,  7,1,8,
        3,9,4,   3,4,2,   3,2,6,   3,6,8,   3,8,9,
        4,9,5,   2,4,11,  6,2,10,  8,6,7,   9,8,1
    };
    for (int s = 0; s < subdiv; ++s) {
        std::unordered_map<uint64_t, int32_t> mid_cache;
        auto midpoint = [&](int32_t a, int32_t b) -> int32_t {
            uint64_t k = edge_key(a, b);
            auto it = mid_cache.find(k);
            if (it != mid_cache.end()) return it->second;
            int32_t id = (int32_t)verts.size();
            verts.push_back(vunit((verts[a] + verts[b]) * 0.5) * radius);
            mid_cache[k] = id;
            return id;
        };
        std::vector<int32_t> nf;
        nf.reserve(faces.size() * 4);
        for (size_t i = 0; i < faces.size(); i += 3) {
            int32_t a = faces[i], b = faces[i+1], c = faces[i+2];
            int32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            nf.insert(nf.end(), {a,ab,ca, b,bc,ab, c,ca,bc, ab,bc,ca});
        }
        faces.swap(nf);
    }
}

inline void make_box(double sx, double sy, double sz, int subdiv, double y_shift,
                     std::vector<V3>& verts, std::vector<int32_t>& faces) {
    double hx = 0.5 * sx, hy = 0.5 * sy, hz = 0.5 * sz;
    verts = {
        {-hx,-hy+y_shift,-hz}, { hx,-hy+y_shift,-hz}, { hx, hy+y_shift,-hz}, {-hx, hy+y_shift,-hz},
        {-hx,-hy+y_shift, hz}, { hx,-hy+y_shift, hz}, { hx, hy+y_shift, hz}, {-hx, hy+y_shift, hz},
    };
    // Outward-facing CCW triangles
    faces = {
        0,2,1, 0,3,2, // -Z
        4,5,6, 4,6,7, // +Z
        0,4,7, 0,7,3, // -X
        1,2,6, 1,6,5, // +X
        0,1,5, 0,5,4, // -Y
        3,7,6, 3,6,2  // +Y
    };
    for (int s = 0; s < subdiv; ++s) {
        std::unordered_map<uint64_t, int32_t> mid_cache;
        auto midpoint = [&](int32_t a, int32_t b) -> int32_t {
            uint64_t k = edge_key(a, b);
            auto it = mid_cache.find(k);
            if (it != mid_cache.end()) return it->second;
            int32_t id = (int32_t)verts.size();
            verts.push_back((verts[a] + verts[b]) * 0.5);
            mid_cache[k] = id;
            return id;
        };
        std::vector<int32_t> nf;
        nf.reserve(faces.size() * 4);
        for (size_t i = 0; i < faces.size(); i += 3) {
            int32_t a = faces[i], b = faces[i+1], c = faces[i+2];
            int32_t ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
            nf.insert(nf.end(), {a,ab,ca, b,bc,ab, c,ca,bc, ab,bc,ca});
        }
        faces.swap(nf);
    }
}

// =========================================================================
// Procedural Scene 1: sphere (0 external bytes!)
// =========================================================================

inline SceneData build_sphere(int max_steps_override = -1) {
    SceneData s;
    s.name = "sphere";
    s.tri_ke = 20.0f; s.tri_ka = 40.0f; s.edge_ke = 0.003f;
    s.body_friction = 0.6f; s.cloth_friction = 0.6f;
    s.query_radius = 0.020f; s.use_dat = 1;
    s.default_iters = 6; s.nedo_iters = 15;
    s.total_substeps = (max_steps_override > 0) ? max_steps_override : 1800;

    const int n = 51, layers = 5;
    const double side = 1.1, radius = 0.2, height = 0.1, gap = 0.008;
    const double rot_deg = 18.0;
    s.rest.reserve(layers * n * n * 3);
    s.faces.reserve(layers * (n - 1) * (n - 1) * 6);
    for (int l = 0; l < layers; ++l) {
        double ang = l * rot_deg * M_PI / 180.0;
        double cs = std::cos(ang), sn = std::sin(ang);
        int base_v = l * n * n;
        for (int ix = 0; ix < n; ++ix) {
            double x = -0.5 * side + side * ix / (n - 1);
            for (int iz = 0; iz < n; ++iz) {
                double z = -0.5 * side + side * iz / (n - 1);
                double rx = cs * x + sn * z;
                double ry = 2.0 * radius + height + l * gap;
                double rz = -sn * x + cs * z;
                s.rest.push_back((float)rx);
                s.rest.push_back((float)ry);
                s.rest.push_back((float)rz);
            }
        }
        for (int ix = 0; ix < n - 1; ++ix) {
            for (int iz = 0; iz < n - 1; ++iz) {
                int a = base_v + ix * n + iz;
                int b = a + n;
                s.faces.insert(s.faces.end(), {a, b + 1, b, a, a + 1, b + 1});
            }
        }
    }
    s.init_pos = s.rest;
    finalize_cloth_model(s, 0.4f);

    std::vector<V3> sp_v, gr_v;
    std::vector<int32_t> sp_f, gr_f;
    make_icosphere(4, radius, sp_v, sp_f);
    make_box(3.6, 0.1, 3.6, 3, -0.05, gr_v, gr_f);

    int n_sp = (int)sp_v.size(), n_gr = (int)gr_v.size();
    s.n_bverts = n_sp + n_gr;
    std::vector<int32_t> raw_bf = sp_f;
    for (int32_t idx : gr_f) raw_bf.push_back(idx + n_sp);
    split_body_components(raw_bf, s.n_bverts, s.n_bcomps, s.comp_f_off, s.comp_faces);

    s.body_seq.resize((size_t)(s.total_substeps + 1) * s.n_bverts * 3);
    for (int step = 0; step <= s.total_substeps; ++step) {
        double t = step * (double)s.dt;
        double frac = std::min(1.0, std::max(0.0, (t - 2.0) / 2.0));
        double ang = 2.0 * M_PI * (6*std::pow(frac,5) - 15*std::pow(frac,4) + 10*std::pow(frac,3));
        double cs = std::cos(ang), sn = std::sin(ang);
        float* dst = &s.body_seq[(size_t)step * s.n_bverts * 3];
        for (int i = 0; i < n_sp; ++i) {
            const V3& p = sp_v[i];
            dst[3*i + 0] = (float)(cs * p.x + sn * p.z);
            dst[3*i + 1] = (float)(p.y + radius);
            dst[3*i + 2] = (float)(-sn * p.x + cs * p.z);
        }
        for (int i = 0; i < n_gr; ++i) {
            const V3& p = gr_v[i];
            dst[3*(n_sp + i) + 0] = (float)p.x;
            dst[3*(n_sp + i) + 1] = (float)p.y;
            dst[3*(n_sp + i) + 2] = (float)p.z;
        }
    }
    s.init_body.assign(s.body_seq.begin(), s.body_seq.begin() + s.n_bverts * 3);
    return s;
}

// =========================================================================
// Procedural Scenes 2 & 3: beam-mass-ratio & beam-stiffness-ratio (0 external bytes!)
// =========================================================================

inline SceneData build_layered_beam(bool mass_ratio, int max_steps_override = -1) {
    SceneData s;
    s.name = mass_ratio ? "beam-mass-ratio" : "beam-stiffness-ratio";
    s.dt = 1.0f / 120.0f;
    s.gravity = 9.81f;
    s.damping_rate = 8.0f;
    s.body_stiffness = 0.0f;
    s.cloth_stiffness = 0.0f;
    s.use_dat = 0;
    s.default_iters = 15; s.nedo_iters = 15;
    s.save_stride = 4;
    s.total_substeps = (max_steps_override > 0) ? max_steps_override : 240;

    const int nx = 16, ny = 2, nz = 2, bands = 8;
    const double cs = 0.025;
    auto vid = [&](int ix, int iy, int iz) { return (ix * (ny + 1) + iy) * (nz + 1) + iz; };
    int V = (nx + 1) * (ny + 1) * (nz + 1);
    std::vector<V3> rest_v(V);
    std::vector<double> dist(V);
    s.pinned.assign(V, 0);
    for (int ix = 0; ix <= nx; ++ix)
        for (int iy = 0; iy <= ny; ++iy)
            for (int iz = 0; iz <= nz; ++iz) {
                int id = vid(ix, iy, iz);
                rest_v[id] = {ix * cs, iy * cs, iz * cs};
                dist[id] = ix * cs;
                if (dist[id] < 1e-8) s.pinned[id] = 1;
            }

    static const int kOrders[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    s.tets.clear();
    std::vector<int> tet_band;
    double band_len = nx * cs / bands;
    for (int o = 0; o < 6; ++o) {
        for (int ix = 0; ix < nx; ++ix)
            for (int iy = 0; iy < ny; ++iy)
                for (int iz = 0; iz < nz; ++iz) {
                    int c[3] = {ix, iy, iz};
                    int id[4];
                    id[0] = vid(c[0], c[1], c[2]);
                    for (int k = 0; k < 3; ++k) {
                        c[kOrders[o][k]] += 1;
                        id[k + 1] = vid(c[0], c[1], c[2]);
                    }
                    V3 e0 = rest_v[id[1]] - rest_v[id[0]];
                    V3 e1 = rest_v[id[2]] - rest_v[id[0]];
                    V3 e2 = rest_v[id[3]] - rest_v[id[0]];
                    if (vdot(e0, vcross(e1, e2)) < 0.0) std::swap(id[1], id[2]);
                    for (int k = 0; k < 4; ++k) s.tets.push_back(id[k]);
                    double md = 0.25 * (dist[id[0]] + dist[id[1]] + dist[id[2]] + dist[id[3]]);
                    tet_band.push_back(((int)std::floor(md / band_len)) % 2);
                }
    }

    if (mass_ratio) { // vertical: true -> swap x/y and negate y
        for (auto& v : rest_v) v = {v.y, -v.x, v.z};
    }
    s.rest.resize(3 * V);
    for (int i = 0; i < V; ++i) {
        s.rest[3*i] = (float)rest_v[i].x;
        s.rest[3*i+1] = (float)rest_v[i].y;
        s.rest[3*i+2] = (float)rest_v[i].z;
    }
    s.init_pos = s.rest;

    std::vector<float> tdens, tsc;
    if (mass_ratio) {
        tdens.resize(tet_band.size());
        for (size_t t = 0; t < tet_band.size(); ++t) tdens[t] = (tet_band[t] == 0) ? 10.0f : 1000.0f;
        finalize_tet_model(s, 1000.0f, 100000.0f, 0.3f, false, tdens, {});
    } else {
        tsc.resize(tet_band.size());
        for (size_t t = 0; t < tet_band.size(); ++t) tsc[t] = (tet_band[t] == 0) ? 1.0f : 100.0f;
        finalize_tet_model(s, 1000.0f, 10000.0f, 0.3f, false, {}, tsc);
    }
    return s;
}

// =========================================================================
// Data-Backed Cloth Scenes (rumba, ballet, two-layers, kick, jump, franka, breakdancing, basketball, twist)
// =========================================================================

inline void interp_body_frame(
    const std::vector<float>& bverts, const std::vector<double>& times,
    int n_frames, int n_bv, double t_rel, float* out_xyz
) {
    if (n_frames <= 1) {
        std::memcpy(out_xyz, bverts.data(), (size_t)n_bv * 3 * sizeof(float));
        return;
    }
    double t = times[0] + t_rel;
    auto it = std::upper_bound(times.begin(), times.end(), t);
    int idx = std::min(std::max((int)(it - times.begin()) - 1, 0), n_frames - 2);
    double span = times[idx + 1] - times[idx];
    float frac = (span <= 0.0) ? 0.0f : (float)std::min(1.0, std::max(0.0, (t - times[idx]) / span));
    const float* a = &bverts[(size_t)idx * n_bv * 3];
    const float* b = &bverts[(size_t)(idx + 1) * n_bv * 3];
    int n3 = n_bv * 3;
    for (int i = 0; i < n3; ++i) out_xyz[i] = a[i] + frac * (b[i] - a[i]);
}

inline void eval_attachments(
    const float* body_xyz, int n_at,
    const std::vector<int32_t>& body_ids,
    const std::vector<float>& bary,
    const std::vector<float>& offset,
    float* out_xyz
) {
    auto bv = [&](int id) -> V3 { return {body_xyz[3*id], body_xyz[3*id+1], body_xyz[3*id+2]}; };
    for (int a = 0; a < n_at; ++a) {
        V3 p0 = bv(body_ids[3*a]), p1 = bv(body_ids[3*a+1]), p2 = bv(body_ids[3*a+2]);
        V3 first = vunit(p1 - p0);
        V3 normal = vunit(vcross(first, p2 - p0));
        V3 second = vcross(normal, first);
        V3 base = p0 * bary[3*a] + p1 * bary[3*a+1] + p2 * bary[3*a+2];
        V3 tgt = base + first * offset[3*a] + second * offset[3*a+1] + normal * offset[3*a+2];
        out_xyz[3*a] = (float)tgt.x; out_xyz[3*a+1] = (float)tgt.y; out_xyz[3*a+2] = (float)tgt.z;
    }
}

inline SceneData build_garment_scene(const std::string& name, const std::string& data_dir, int max_steps_override = -1) {
    SceneData s;
    s.name = name;
    float density = 0.2f;
    bool exclude_hands = false;
    double hold_seconds = 0.0;

    if (name == "two-layers") {
        density = 0.25f; s.tri_ke = 15.0f; s.tri_ka = 25.0f; s.edge_ke = 0.0005f;
        s.body_friction = 0.7f; s.cloth_friction = 0.8f;
        s.body_radius = 0.005f; s.body_stiffness = 2000.0f;
        s.query_radius = 0.008f; s.filter_rings = 1; s.default_iters = 8; s.nedo_iters = 5;
    } else if (name == "ballet") {
        density = 0.25f; s.tri_ke = 12.0f; s.tri_ka = 22.0f; s.edge_ke = 0.0015f;
        s.body_friction = 0.8f; s.cloth_friction = 0.8f;
        s.body_radius = 0.004f; s.query_radius = 0.007f; s.filter_rings = 2;
        s.default_iters = 15; s.nedo_iters = 5;
    } else if (name == "rumba") {
        density = 0.15f; s.tri_ke = 12.0f; s.tri_ka = 25.0f; s.edge_ke = 0.000004f;
        s.body_friction = 0.5f; s.cloth_friction = 0.6f;
        s.body_radius = 0.005f; s.body_stiffness = 2000.0f; s.cloth_radius = 0.001f;
        s.query_radius = 0.006f; s.filter_rings = 1; s.stitch_stiffness = 10.0f;
        s.default_iters = 5; s.nedo_iters = 5; s.save_stride = 12;
    } else if (name == "jump") {
        density = 0.2f; s.tri_ke = 12.0f; s.tri_ka = 20.0f; s.edge_ke = 0.0003f;
        s.body_friction = 0.3f; s.cloth_friction = 0.5f;
        s.body_radius = 0.008f; s.body_stiffness = 2000.0f;
        s.query_radius = 0.010f; s.filter_rings = 1; s.default_iters = 5; s.nedo_iters = 5;
    } else if (name == "franka") {
        density = 0.4f; s.tri_ke = 25.0f; s.tri_ka = 40.0f; s.edge_ke = 0.001f;
        s.body_friction = 0.8f; s.cloth_friction = 0.3f;
        s.body_radius = 0.008f; s.cloth_stiffness = 300.0f;
        s.query_radius = 0.007f; s.filter_rings = 1; hold_seconds = 2.0;
        s.default_iters = 5; s.nedo_iters = 5;
    } else if (name == "kick") {
        density = 0.2f; s.tri_ke = 22.0f; s.tri_ka = 41.0f; s.edge_ke = 0.001f;
        s.query_radius = 0.020f; s.stitch_stiffness = 1000.0f; s.attach_stiffness = 1000.0f;
        s.default_iters = 40; s.nedo_iters = 40; s.save_stride = 12;
    } else if (name == "breakdancing") {
        density = 0.2f; s.body_radius = 0.003f; s.cloth_friction = 0.6f;
        s.query_radius = 0.020f; s.attach_stiffness = 1000.0f; exclude_hands = true;
        s.default_iters = 8; s.nedo_iters = 15;
    } else if (name == "basketball") {
        density = 0.2f; s.cloth_friction = 0.6f; s.query_radius = 0.020f;
        s.attach_stiffness = 1000.0f; exclude_hands = true; s.default_iters = 20; s.nedo_iters = 20;
    } else if (name == "twist") {
        density = 0.4f; s.tri_ke = 50.0f; s.tri_ka = 50.0f; s.edge_ke = 0.005f;
        s.body_friction = 0.2f; s.cloth_friction = 0.2f;
        s.dt = 1.0f / 600.0f; s.gravity = 0.0f; s.body_stiffness = 0.0f;
        s.cloth_radius = 0.0015f; s.query_radius = 0.002f;
        s.default_iters = 8; s.nedo_iters = 10;
    } else {
        throw std::runtime_error("Unknown garment scene: " + name);
    }

    std::string dir = data_dir + "/" + name;
    auto gar = npz::load(dir + "/garment.npz");
    auto bod = npz::load(dir + "/body.npz");

    s.rest = gar.at("rest").as_f32();
    s.init_pos = gar.at("cloth_positions").as_f32();
    s.init_vel = gar.at("cloth_velocities").as_f32();
    s.faces = gar.at("triangles").as_i32();
    if (gar.has("stitch_indices")) {
        s.stitch_idx = gar.at("stitch_indices").as_i32();
        s.stitch_ratio = gar.at("stitch_ratio").as_f32();
    }

    if (name == "twist") {
        int V = (int)s.rest.size() / 3;
        float ymin = 1e30f, ymax = -1e30f;
        for (int i = 0; i < V; ++i) { ymin = std::min(ymin, s.rest[3*i+1]); ymax = std::max(ymax, s.rest[3*i+1]); }
        s.pinned.assign(V, 0);
        std::vector<int32_t> pids;
        for (int i = 0; i < V; ++i) {
            float y = s.rest[3*i+1];
            if (std::fabs(y - ymin) < 1e-5f || std::fabs(y - ymax) < 1e-5f) {
                s.pinned[i] = 1; pids.push_back(i);
            }
        }
        s.n_pins = (int)pids.size();
        const double omega = 1.0471975511965976;
        int twist_steps = (int)std::llround(2.0 * M_PI * 3.0 / omega / (double)s.dt) + 1;
        s.total_substeps = (max_steps_override > 0) ? max_steps_override : std::min(twist_steps, 600);
        s.pin_seq.resize((size_t)s.total_substeps * s.n_pins * 3);
        for (int st = 0; st < s.total_substeps; ++st) {
            double t = (st + 1) * (double)s.dt;
            double elapsed = std::min(std::max(0.0, t - (double)s.dt), (double)(twist_steps - 1) * (double)s.dt);
            float* dst = &s.pin_seq[(size_t)st * s.n_pins * 3];
            for (int k = 0; k < s.n_pins; ++k) {
                int vid = pids[k];
                double x0 = s.rest[3*vid], y0 = s.rest[3*vid+1], z0 = s.rest[3*vid+2];
                double sgn = (y0 >= 0.0) ? 1.0 : -1.0;
                double ang = sgn * elapsed * omega;
                double cs = std::cos(ang), sn = std::sin(ang);
                dst[3*k + 0] = (float)(x0 * cs + z0 * sn);
                dst[3*k + 1] = (float)y0;
                dst[3*k + 2] = (float)(-x0 * sn + z0 * cs);
            }
        }
        finalize_cloth_model(s, density);
        return s;
    }

    // Load attachment IDs BEFORE finalize_cloth_model so Morton reordering remaps them cleanly!
    bool use_attach = (s.attach_stiffness > 0.0f && gar.has("cloth_vertex_ids"));
    if (use_attach) {
        s.attach_ids = gar.at("cloth_vertex_ids").as_i32();
    }
    finalize_cloth_model(s, density);

    // Body mesh + motion sequence
    auto bverts = bod.at("vertices").as_f32();
    auto btimes = bod.at("timestamps").as_f64();
    const auto& bshape = bod.at("vertices").shape;
    int n_frames = (int)bshape[0], n_bv = (int)bshape[1];
    s.n_bverts = n_bv;
    std::vector<int32_t> raw_bf = (exclude_hands && bod.has("body_triangles_without_hands"))
        ? bod.at("body_triangles_without_hands").as_i32()
        : bod.at("body_triangles").as_i32();
    split_body_components(raw_bf, n_bv, s.n_bcomps, s.comp_f_off, s.comp_faces);

    double duration = (btimes.back() - btimes.front()) + hold_seconds;
    int full_steps = (int)std::floor(duration / (double)s.dt);
    s.total_substeps = (max_steps_override > 0) ? std::min(max_steps_override, std::max(1, full_steps)) : std::min(600, std::max(1, full_steps));

    s.body_seq.resize((size_t)(s.total_substeps + 1) * n_bv * 3);
    for (int st = 0; st <= s.total_substeps; ++st) {
        interp_body_frame(bverts, btimes, n_frames, n_bv, st * (double)s.dt, &s.body_seq[(size_t)st * n_bv * 3]);
    }
    s.init_body.assign(s.body_seq.begin(), s.body_seq.begin() + n_bv * 3);

    if (use_attach) {
        auto abids = gar.at("body_vertex_ids").as_i32();
        auto abary = gar.at("barycentric").as_f32();
        auto aoff  = gar.at("local_offset").as_f32();
        int n_at = (int)s.attach_ids.size();
        s.attach_init.resize(n_at * 3);
        eval_attachments(s.init_body.data(), n_at, abids, abary, aoff, s.attach_init.data());
        s.attach_seq.resize((size_t)s.total_substeps * n_at * 3);
        for (int st = 0; st < s.total_substeps; ++st) {
            eval_attachments(&s.body_seq[(size_t)(st + 1) * n_bv * 3], n_at, abids, abary, aoff, &s.attach_seq[(size_t)st * n_at * 3]);
        }
    }
    return s;
}

// =========================================================================
// Data-Backed Tet Scenes (teapot-flat, teapot-random, squishy-ball)
// =========================================================================

inline SceneData build_teapot_scene(bool random_init, const std::string& data_dir, int max_steps_override = -1) {
    SceneData s;
    s.name = random_init ? "teapot-random" : "teapot-flat";
    s.dt = random_init ? (1.0f / 300.0f) : (1.0f / 120.0f);
    s.gravity = 0.0f;
    s.damping_rate = random_init ? 6.0f : 8.0f;
    s.body_stiffness = 0.0f; s.cloth_stiffness = 0.0f;
    s.use_dat = 0;
    s.default_iters = random_init ? 30 : 5;
    s.nedo_iters = random_init ? 30 : 5;
    s.save_stride = random_init ? 10 : 4;
    s.total_substeps = (max_steps_override > 0) ? max_steps_override : (random_init ? 600 : 480);

    auto f = npz::load(data_dir + "/teapot/pot.npz");
    s.rest = f.at("rest").as_f32();
    s.tets = f.at("tets").as_i32();
    int V = (int)s.rest.size() / 3;
    s.init_pos = s.rest;
    if (!random_init) {
        for (int i = 0; i < V; ++i) s.init_pos[3*i + 1] = 0.0f;
    } else {
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (int i = 0; i < V; ++i)
            for (int d = 0; d < 3; ++d) {
                lo[d] = std::min(lo[d], s.rest[3*i + d]);
                hi[d] = std::max(hi[d], s.rest[3*i + d]);
            }
        std::mt19937_64 rng(42);
        for (int i = 0; i < V; ++i)
            for (int d = 0; d < 3; ++d) {
                std::uniform_real_distribution<float> u(lo[d], hi[d]);
                s.init_pos[3*i + d] = u(rng);
            }
    }
    finalize_tet_model(s, 1000.0f, random_init ? 100000.0f : 10000.0f, 0.3f, false);
    return s;
}

inline SceneData build_squishy_ball_scene(const std::string& data_dir, int max_steps_override = -1) {
    SceneData s;
    s.name = "squishy-ball";
    s.dt = 1.0f / 300.0f;
    s.gravity = 9.81f;
    s.body_radius = 0.002f; s.body_stiffness = 1000.0f; s.body_friction = 0.6f;
    s.cloth_radius = 0.002f; s.cloth_stiffness = 1000.0f; s.cloth_friction = 0.6f;
    s.query_radius = 0.005f; s.rest_exclusion_radius = 0.0025f;
    s.use_dat = 1; s.predictor_gravity = 1;
    s.default_iters = 15; s.nedo_iters = 15;
    s.total_substeps = (max_steps_override > 0) ? max_steps_override : 600;

    auto f = npz::load(data_dir + "/squishy-ball/ball_e10.npz");
    auto verts_d = f.at("vertices").as_f64();
    s.tets = f.at("tets").as_i32();
    int V = (int)verts_d.size() / 3;

    double lo[3] = {1e30, 1e30, 1e30}, hi[3] = {-1e30, -1e30, -1e30};
    for (int i = 0; i < V; ++i)
        for (int d = 0; d < 3; ++d) { lo[d] = std::min(lo[d], verts_d[3*i+d]); hi[d] = std::max(hi[d], verts_d[3*i+d]); }
    double cen[3] = {0.5*(lo[0]+hi[0]), 0.5*(lo[1]+hi[1]), 0.5*(lo[2]+hi[2])};
    double scale = 0.3 / std::max({hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]});

    // Tilt 20 deg around X, then 35 deg around Z
    double ax = 20.0 * M_PI / 180.0, az = 35.0 * M_PI / 180.0;
    double cx = std::cos(ax), sx = std::sin(ax), cz = std::cos(az), sz = std::sin(az);
    std::vector<V3> rv(V);
    double ymin = 1e30;
    for (int i = 0; i < V; ++i) {
        double x = (verts_d[3*i] - cen[0]) * scale;
        double y = (verts_d[3*i+1] - cen[1]) * scale;
        double z = (verts_d[3*i+2] - cen[2]) * scale;
        // Rx
        double y1 = cx * y - sx * z, z1 = sx * y + cx * z;
        // Rz
        double x2 = cz * x - sz * y1, y2 = sz * x + cz * y1;
        rv[i] = {x2, y2, z1};
        ymin = std::min(ymin, y2);
    }
    s.rest.resize(3 * V);
    for (int i = 0; i < V; ++i) {
        s.rest[3*i]   = (float)rv[i].x;
        s.rest[3*i+1] = (float)(rv[i].y + (0.5 - ymin));
        s.rest[3*i+2] = (float)rv[i].z;
    }
    s.init_pos = s.rest;
    finalize_tet_model(s, 1000.0f, 100000.0f, 0.4f, true);

    // Static ground box (unsubdivided, matching NeDO examples/scenes.py)
    std::vector<V3> gr_v;
    std::vector<int32_t> gr_f;
    make_box(3.0, 0.5, 3.0, 0, -0.25, gr_v, gr_f);
    s.n_bverts = (int)gr_v.size();
    s.init_body.resize(3 * s.n_bverts);
    for (int i = 0; i < s.n_bverts; ++i) {
        s.init_body[3*i] = (float)gr_v[i].x;
        s.init_body[3*i+1] = (float)gr_v[i].y;
        s.init_body[3*i+2] = (float)gr_v[i].z;
    }
    split_body_components(gr_f, s.n_bverts, s.n_bcomps, s.comp_f_off, s.comp_faces);
    return s;
}

inline std::vector<std::string> all_scene_names() {
    return {
        // 3 procedural (0 external bytes)
        "sphere", "beam-mass-ratio", "beam-stiffness-ratio",
        // 9 data-backed cloth scenes
        "rumba", "ballet", "two-layers", "jump", "franka", "twist", "kick", "breakdancing", "basketball",
        // 3 data-backed tet scenes
        "teapot-flat", "teapot-random", "squishy-ball"
    };
}

inline bool is_procedural(const std::string& name) {
    return name == "sphere" || name == "beam-mass-ratio" || name == "beam-stiffness-ratio";
}

inline SceneData load_scene(const std::string& name, const std::string& data_dir, int max_steps_override = -1) {
    if (name == "sphere") return build_sphere(max_steps_override);
    if (name == "beam-mass-ratio") return build_layered_beam(true, max_steps_override);
    if (name == "beam-stiffness-ratio") return build_layered_beam(false, max_steps_override);
    if (name == "teapot-flat") return build_teapot_scene(false, data_dir, max_steps_override);
    if (name == "teapot-random") return build_teapot_scene(true, data_dir, max_steps_override);
    if (name == "squishy-ball") return build_squishy_ball_scene(data_dir, max_steps_override);
    return build_garment_scene(name, data_dir, max_steps_override);
}

} // namespace bench
