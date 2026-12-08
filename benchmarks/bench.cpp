#include "cuda_cloth.h"
#include "scenes.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

struct Quality {
    float edge_bad = 0.0f;
    float edge_p99 = 1.0f;
    float inv_ratio = 0.0f;
    float min_vol_ratio = 1.0f;
    bool finite = true;
};

static Quality eval_quality(const bench::SceneData& s, const std::vector<float>& pos) {
    Quality q{};
    for (float v : pos) {
        if (!std::isfinite(v)) { q.finite = false; return q; }
    }
    // Edge stretch metrics (computed identically for cloth & tet boundary edges)
    if (s.E > 0) {
        int bad = 0;
        std::vector<float> stretches(s.E);
        for (int e = 0; e < s.E; ++e) {
            int a = s.edges[2*e], b = s.edges[2*e+1];
            float dx = pos[3*b] - pos[3*a];
            float dy = pos[3*b+1] - pos[3*a+1];
            float dz = pos[3*b+2] - pos[3*a+2];
            float el = std::sqrt(dx*dx + dy*dy + dz*dz);
            float st = el / std::max(s.rest_elen[e], 1e-8f);
            stretches[e] = st;
            if (st > 1.5f || st < 0.5f) bad++;
        }
        q.edge_bad = (float)bad / (float)s.E;
        size_t idx = (size_t)(0.99 * (stretches.size() - 1));
        std::nth_element(stretches.begin(), stretches.begin() + idx, stretches.end());
        q.edge_p99 = stretches[idx];
    }
    if (s.is_tet && s.T > 0) {
        int inv_cnt = 0;
        float min_j = 1e30f;
        for (int t = 0; t < s.T; ++t) {
            int i = s.tets[4*t], j = s.tets[4*t+1], k = s.tets[4*t+2], l = s.tets[4*t+3];
            auto g = [&](int u) -> bench::V3 { return {pos[3*u], pos[3*u+1], pos[3*u+2]}; };
            bench::V3 pi = g(i);
            bench::V3 ds0 = g(j) - pi, ds1 = g(k) - pi, ds2 = g(l) - pi;
            const float* d = &s.tet_dm_inv[9*t];
            bench::V3 f0 = ds0*d[0] + ds1*d[3] + ds2*d[6];
            bench::V3 f1 = ds0*d[1] + ds1*d[4] + ds2*d[7];
            bench::V3 f2 = ds0*d[2] + ds1*d[5] + ds2*d[8];
            float det = (float)bench::vdot(f0, bench::vcross(f1, f2));
            if (det < min_j) min_j = det;
            if (det <= 0.0f) inv_cnt++;
        }
        q.inv_ratio = (float)inv_cnt / (float)s.T;
        q.min_vol_ratio = min_j;
    }
    return q;
}

static bool run_scene(
    const std::string& name, const std::string& data_dir,
    int iters_override, bool match_nedo_k, int steps_override, float tol_override, float rq_override, int n_runs
) {
    bench::SceneData s = bench::load_scene(name, data_dir, steps_override);
    int K = (iters_override > 0) ? iters_override : (match_nedo_k ? s.nedo_iters : s.default_iters);
    if (rq_override > 0.0f) s.query_radius = rq_override;

    void* eng = cuda_engine_create();
    cuda_engine_init(
        eng,
        s.V, s.F, s.E, s.H,
        s.rest.data(), s.mass.data(), s.pinned.data(),
        s.faces.data(), s.dm_inv.data(), s.face_area.data(),
        s.hinges.data(), s.bend_weight.data(), s.edges.data(),
        s.vt_fo.data(), s.vt_ft.data(), (int)s.vt_ft.size(),
        s.ee_fo.data(), s.ee_ft.data(), (int)s.ee_ft.size(),
        (int)s.stitch_ratio.size(),
        s.stitch_idx.empty() ? nullptr : s.stitch_idx.data(),
        s.stitch_ratio.empty() ? nullptr : s.stitch_ratio.data(),
        s.stitch_stiffness,
        (int)s.attach_ids.size(),
        s.attach_ids.empty() ? nullptr : s.attach_ids.data(),
        s.attach_init.empty() ? nullptr : s.attach_init.data(),
        s.attach_stiffness,
        s.n_bverts, s.n_bcomps, s.comp_f_off.data(),
        s.comp_faces.empty() ? nullptr : s.comp_faces.data(),
        s.init_body.empty() ? nullptr : s.init_body.data(),
        s.dt, s.gravity, s.damping_rate,
        s.tri_ke, s.tri_ka,
        s.body_radius, s.body_stiffness, s.body_friction,
        s.cloth_radius, s.cloth_stiffness, s.cloth_friction,
        s.friction_eps,
        s.query_radius, s.dat_gamma, s.edge_eps,
        s.max_vert_disp, s.use_dat
    );
    if (s.is_tet) {
        cuda_engine_set_tets(
            eng, s.T, s.tets.data(), s.tet_dm_inv.data(), s.tet_vol_scaled.data(),
            s.tet_mu, s.tet_lam, s.predictor_gravity
        );
    }
    if (tol_override > 0.0f) cuda_engine_set_early_exit(eng, tol_override);

    float *d_pos = nullptr, *d_vel = nullptr;
    float *d_bseq = nullptr, *d_aseq = nullptr, *d_pseq = nullptr;
    check_cuda(cudaMalloc(&d_pos, (size_t)s.V * 3 * sizeof(float)), "malloc d_pos");
    check_cuda(cudaMalloc(&d_vel, (size_t)s.V * 3 * sizeof(float)), "malloc d_vel");
    check_cuda(cudaMemcpy(d_pos, s.init_pos.data(), (size_t)s.V * 3 * sizeof(float), cudaMemcpyHostToDevice), "cpy pos");
    check_cuda(cudaMemcpy(d_vel, s.init_vel.data(), (size_t)s.V * 3 * sizeof(float), cudaMemcpyHostToDevice), "cpy vel");

    if (!s.body_seq.empty()) {
        check_cuda(cudaMalloc(&d_bseq, s.body_seq.size() * sizeof(float)), "malloc d_bseq");
        check_cuda(cudaMemcpy(d_bseq, s.body_seq.data(), s.body_seq.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy bseq");
    }
    if (!s.attach_seq.empty()) {
        check_cuda(cudaMalloc(&d_aseq, s.attach_seq.size() * sizeof(float)), "malloc d_aseq");
        check_cuda(cudaMemcpy(d_aseq, s.attach_seq.data(), s.attach_seq.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy aseq");
    }
    if (!s.pin_seq.empty()) {
        check_cuda(cudaMalloc(&d_pseq, s.pin_seq.size() * sizeof(float)), "malloc d_pseq");
        check_cuda(cudaMemcpy(d_pseq, s.pin_seq.data(), s.pin_seq.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy pseq");
    }

    // Warmup (instantiates CUDA conditional graph & warms GPU clocks)
    int warm = std::min(5, s.total_substeps);
    cuda_engine_set_state_gpu(eng, (uint64_t)d_pos, (uint64_t)d_vel);
    cuda_engine_step_many_gpu(eng, warm, (uint64_t)d_bseq, (uint64_t)d_aseq, (uint64_t)d_pseq, K);
    cuda_engine_sync(eng);

    // Timed rollout(s) — median over n_runs
    std::vector<double> secs;
    int64_t cnt[5] = {};
    int32_t info[4] = {};
    double us[9] = {};
    std::vector<float> out_pos(s.V * 3), out_vel(s.V * 3);
    Quality q{};
    bool any_ovf = false, any_nan = false;

    for (int r = 0; r < n_runs; ++r) {
        cuda_engine_set_state_gpu(eng, (uint64_t)d_pos, (uint64_t)d_vel);
        cuda_engine_reset_stats(eng);
        cuda_engine_sync(eng);

        auto t0 = std::chrono::steady_clock::now();
        cuda_engine_step_many_gpu(eng, s.total_substeps, (uint64_t)d_bseq, (uint64_t)d_aseq, (uint64_t)d_pseq, K);
        cuda_engine_sync(eng);
        auto t1 = std::chrono::steady_clock::now();
        secs.push_back(std::chrono::duration<double>(t1 - t0).count());

        cuda_engine_get_stats(eng, cnt, info, us);
        if (info[3] != 0) any_ovf = true;
        if (r == n_runs - 1) {
            cuda_engine_get_state_gpu(eng, (uint64_t)d_pos, (uint64_t)d_vel);
            check_cuda(cudaMemcpy(out_pos.data(), d_pos, out_pos.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h pos");
            q = eval_quality(s, out_pos);
            if (!q.finite) any_nan = true;
        }
    }
    std::sort(secs.begin(), secs.end());
    double sec = secs[secs.size() / 2];
    double ms_sub = (sec * 1000.0) / s.total_substeps;
    // Real-time factor: simulated time per second of wall-clock time (>1 = faster than real time)
    double rtf = ((double)s.total_substeps * (double)s.dt) / sec;

    if (s.is_tet) {
        std::printf(
            "%-20s | %-5s | %6d %6d | %4d | K=%2d | %7.2fx RTF | %6.3f ms/sub | out=%4lld in=%4lld ovf=%d | inv=%.4f minJ=%6.3f e_bad=%.4f e_p99=%5.3f%s\n",
            s.name.c_str(), "tet",
            s.V, s.T, s.total_substeps, K,
            rtf, ms_sub,
            (long long)cnt[1], (long long)cnt[2], any_ovf ? 1 : 0,
            q.inv_ratio, q.min_vol_ratio, q.edge_bad, q.edge_p99,
            any_nan ? " [NaN!]" : ""
        );
    } else {
        std::printf(
            "%-20s | %-5s | %6d %6d | %4d | K=%2d | %7.2fx RTF | %6.3f ms/sub | out=%4lld in=%4lld ovf=%d | bad=%.4f p99=%6.3f%s\n",
            s.name.c_str(), "cloth",
            s.V, s.F, s.total_substeps, K,
            rtf, ms_sub,
            (long long)cnt[1], (long long)cnt[2], any_ovf ? 1 : 0,
            q.edge_bad, q.edge_p99,
            any_nan ? " [NaN!]" : ""
        );
    }
    std::fflush(stdout);

    if (d_pseq) cudaFree(d_pseq);
    if (d_aseq) cudaFree(d_aseq);
    if (d_bseq) cudaFree(d_bseq);
    cudaFree(d_vel);
    cudaFree(d_pos);
    cuda_engine_destroy(eng);
    return (!any_ovf && !any_nan);
}

static void print_usage() {
    std::printf(
        "Usage: ./bench [scene|procedural|all ...] [options]\n"
        "Options:\n"
        "  --data <dir>   Path to nedo-examples directory (default: data/nedo-examples or ../nedo-examples)\n"
        "  --iters <K>    Override L-BFGS iterations per substep\n"
        "  --match-k      Run each scene at NeDO's exact YAML iteration count\n"
        "  --runs <R>     Repeat each scene R times and report median timing (default: 1)\n"
        "  --steps <N>    Override number of substeps\n"
        "  --tol <T>      Adaptive early-exit tolerance (e.g. 2e-6)\n"
        "  --rq <R>       Override broadphase query_radius\n"
        "  --list         List all 15 supported NeDO benchmark scenes\n"
    );
}

int main(int argc, char** argv) {
    std::string data_dir;
    int iters_override = -1, steps_override = -1, n_runs = 1;
    bool match_nedo_k = false;
    float tol_override = 0.0f, rq_override = -1.0f;
    std::vector<std::string> targets;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--list") {
            for (const auto& n : bench::all_scene_names())
                std::printf("  %-22s (%s)\n", n.c_str(), bench::is_procedural(n) ? "procedural" : "nedo-examples");
            return 0;
        }
        else if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--iters" && i + 1 < argc) iters_override = std::atoi(argv[++i]);
        else if (a == "--match-k") match_nedo_k = true;
        else if (a == "--runs" && i + 1 < argc) n_runs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--steps" && i + 1 < argc) steps_override = std::atoi(argv[++i]);
        else if (a == "--tol" && i + 1 < argc) tol_override = (float)std::atof(argv[++i]);
        else if (a == "--rq" && i + 1 < argc) rq_override = (float)std::atof(argv[++i]);
        else targets.push_back(a);
    }

    if (data_dir.empty()) {
        for (const char* cand : {"data/nedo-examples", "../nedo-examples", "nedo-examples"}) {
            if (fs::exists(cand) && fs::is_directory(cand)) { data_dir = cand; break; }
        }
    }
    if (targets.empty()) targets.push_back("procedural");

    std::vector<std::string> run_list;
    for (const auto& t : targets) {
        if (t == "all") {
            for (const auto& n : bench::all_scene_names()) run_list.push_back(n);
        } else if (t == "procedural") {
            for (const auto& n : bench::all_scene_names())
                if (bench::is_procedural(n)) run_list.push_back(n);
        } else {
            run_list.push_back(t);
        }
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        std::printf("GPU: %s (SM %d.%d, %d SMs, %.1f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }
    std::printf("%-20s | %-5s | %6s %6s | %4s | %4s | %11s | %13s | %-25s | %s\n",
                "Scene", "Type", "Verts", "F/T", "Sub", "K", "RT factor", "ms/substep", "Broadphase", "Quality");
    std::printf("---------------------------------------------------------------------------------------------------------------------------------\n");

    int failures = 0;
    for (const auto& name : run_list) {
        if (!bench::is_procedural(name) && data_dir.empty()) {
            std::printf("%-20s | SKIPPED (run ./scripts/fetch_examples.sh or pass --data <nedo-examples>)\n", name.c_str());
            continue;
        }
        try {
            if (!run_scene(name, data_dir, iters_override, match_nedo_k, steps_override, tol_override, rq_override, n_runs)) {
                failures++;
            }
        } catch (const std::exception& ex) {
            std::printf("%-20s | ERROR: %s\n", name.c_str(), ex.what());
            failures++;
        }
    }
    return (failures == 0) ? 0 : 1;
}
