var e={inputEnc0W:0,inputEnc0B:864,inputEnc2W:960,inputEnc2B:10176,norm1W:10272,norm1B:10368,projW:10464,projB:19680,norm2W:19776,norm2B:19872,mlp0W:19968,mlp0B:56832,mlp2W:57216,mlp2B:94080,outNormW:94176,outNormB:94272,dir0W:94368,dir0B:103584,dir2W:103680,dir2B:103968,scale0W:103971,scale0B:113187,scale2W:113283,scale2B:113571,totalParams:113574};function t(t){let n=t.slice(),r=[[e.inputEnc2W,96,96],[e.projW,96,96],[e.mlp0W,96,384],[e.mlp2W,384,96],[e.dir0W,96,96]];for(let[e,i,a]of r){let r=e;for(let o=0;o<a;o+=32)for(let a=0;a<i;a++)for(let s=0;s<16;s++){let c=e+(o+s)*i+a;n[r++]=t[c],n[r++]=t[c+16*i]}}return n}var n=new Float32Array(1),r=new Uint32Array(n.buffer);function i(e){let t=new Uint16Array(e.length);for(let i=0;i<e.length;i++){n[0]=e[i];let a=r[0],o=a>>>16&32768,s=(a>>>23&255)-127,c=a&8388607;if(s===128)t[i]=o|31744|(c?512:0);else if(s>15)t[i]=o|31744;else if(s>=-14){let e=c+4096>>>13;t[i]=o|(s+15<<10)+e}else if(s>=-24){let e=-14-s,n=(8388608|c)>>>e+13;t[i]=o|n}else t[i]=o}return t}function a(e){let t=new Float32Array(e.length);for(let i=0;i<e.length;i++){let a=e[i],o=(a&32768)<<16,s=a>>>10&31,c=a&1023;if(s===0){if(c===0)r[0]=o;else{let e=c,t=-14;for(;!(e&1024);)e<<=1,t--;r[0]=o|t+127<<23|(e&1023)<<13}}else r[0]=s===31?o|2139095040|c<<13:o|s+112<<23|c<<13;t[i]=n[0]}return t}async function o(e,t){let n=await fetch(e,{signal:t});if(!n.ok)throw Error(`Failed to fetch ${e}: HTTP ${n.status}`);let r=await n.arrayBuffer();t?.throwIfAborted();let i=new Uint8Array(r);if(i.length>=2&&i[0]===31&&i[1]===139){if(typeof DecompressionStream>`u`)throw Error(`DecompressionStream is not supported in this browser`);let e=new DecompressionStream(`gzip`),n=new Blob([i]).stream().pipeThrough(e),r=await new Response(n).arrayBuffer();return t?.throwIfAborted(),r}return r}async function s(e,t){let n=await o(e,t),r=new DataView(n),i=String.fromCharCode(r.getUint8(0),r.getUint8(1),r.getUint8(2),r.getUint8(3));if(i!==`NEDO`)throw Error(`Invalid mesh asset header: ${i}`);let a=r.getUint32(4,!0);if(a!==1)throw Error(`Unsupported mesh asset version: ${a}`);let s=r.getUint32(8,!0),c=r.getUint32(12,!0),l=s*3*4,u=c*4*4;if(n.byteLength!==16+l+u)throw Error(`Unexpected mesh asset byte size: ${n.byteLength}`);return{vertexCount:s,tetCount:c,restPositions:new Float32Array(n,16,s*3),tets:new Uint32Array(n,16+l,c*4)}}async function c(t,n){let r=await o(t,n),i=new DataView(r),a=String.fromCharCode(i.getUint8(0),i.getUint8(1),i.getUint8(2),i.getUint8(3));if(a!==`NEDW`)throw Error(`Invalid weights asset header: ${a}`);let s=i.getUint32(4,!0);if(s!==1&&s!==2)throw Error(`Unsupported weights asset version: ${s}`);let c=i.getUint32(8,!0),l=i.getFloat32(12,!0),u=i.getFloat32(16,!0),d=s===2;if(c!==e.totalParams||r.byteLength!==20+c*(d?2:4))throw Error(`Unexpected weights asset size: ${c} params`);return{paramCount:c,contactScale:l,initialScale:u,weights:d?new Uint16Array(r,20,c):new Float32Array(r,20,c),isF16:d}}var l=1.1,u=.008,d=.1,f=.2,p=3.6,m=.1;function h(e){let t=Math.max(0,Math.min(1,(e-1)/2));return 2*Math.PI*t**3*(10+t*(-15+6*t))}var g=.4,_=.1,v=.4,y=_*2;function b(e){return e!==`ball`}function x(e){return e===`manipulation`||e===`cloth`||e===`ball`?e:`ball`}var S=30*Math.PI/180,C=2883 .toLocaleString(),w=5400 .toLocaleString(),T={manipulation:{scene:`manipulation`,isShell:!0,defaultMode:`pull`,endTime:1/0,camera:{target:[0,.24,0],azimuth:Math.PI-.12,elevation:.72,distance:1.58,fovY:S},shadowHalfExtent:.72,shadowCenterY:.24,pickRadius:.042,grabRadius:.018,ariaLabel:`Interactive T-shirt folding simulation on a tabletop using NeDO`,pullTitle:`Drag the T-shirt to lift and fold; drag empty space or right-click to orbit`,resetLabel:`Reset Shirt`,motionStatLabel:`Peak speed`,initialMotionStat:`0.00 m/s`,initialMeshStat:`3,000 verts · 5,887 tris`},cloth:{scene:`cloth`,isShell:!0,defaultMode:`orbit`,endTime:5,camera:{target:[0,.29,0],azimuth:Math.atan2(2,3),elevation:Math.atan2(1.2,Math.hypot(2,3)),distance:2.32,fovY:S},shadowHalfExtent:1.15,shadowCenterY:.25,pickRadius:.032,grabRadius:.022,ariaLabel:`Three square cloth layers falling onto a sphere that then turns once`,pullTitle:`Pull the mesh by dragging (or hold Shift while dragging)`,resetLabel:`Drop Again`,motionStatLabel:`Sphere turn`,initialMotionStat:`0° / 360°`,initialMeshStat:`${C} verts · ${w} tris`},ball:{scene:`ball`,isShell:!1,defaultMode:`orbit`,endTime:1/0,camera:{target:[0,.38,0],azimuth:Math.atan2(1.06,1.72),elevation:Math.asin(.34/Math.hypot(1.06,.34,1.72)),distance:Math.hypot(1.06,.34,1.72),fovY:S},shadowHalfExtent:.72,shadowCenterY:.25,pickRadius:.025,grabRadius:.04,ariaLabel:`Interactive 3D WebGPU simulation of a volumetric squishy ball dropping onto the floor using NeDO`,pullTitle:`Pull the mesh by dragging (or hold Shift while dragging)`,resetLabel:`Drop Again`,motionStatLabel:`Inverted tets`,initialMotionStat:`0`,initialMeshStat:`2,068 verts · 5,863 tets`}};function E(e,t){let n=(1+Math.sqrt(5))/2,r=(e,t,n)=>{let r=Math.hypot(e,t,n);return[e/r,t/r,n/r]},i=[[-1,n,0],[1,n,0],[-1,-n,0],[1,-n,0],[0,-1,n],[0,1,n],[0,-1,-n],[0,1,-n],[n,0,-1],[n,0,1],[-n,0,-1],[-n,0,1]].map(([e,t,n])=>r(e,t,n)),a=[[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]],o=new Map,s=(e,t)=>{let n=e<t?e*65536+t:t*65536+e,a=o.get(n);if(a!==void 0)return a;let s=i[e],c=i[t],l=i.push(r(s[0]+c[0],s[1]+c[1],s[2]+c[2]))-1;return o.set(n,l),l};for(let e=0;e<t;e++){let e=Array(a.length*4),t=0;for(let n=0;n<a.length;n++){let[r,i,o]=a[n],c=s(r,i),l=s(i,o),u=s(o,r);e[t++]=[r,c,u],e[t++]=[c,i,l],e[t++]=[u,l,o],e[t++]=[c,l,u]}a=e}let c=new Uint16Array(a.length*3);for(let e=0;e<a.length;e++){let t=a[e];c[3*e]=t[0],c[3*e+1]=t[1],c[3*e+2]=t[2]}let l=new Float32Array(i.length*6);for(let t=0;t<i.length;t++){let[n,r,a]=i[t],o=t*6;l[o]=e*n,l[o+1]=e*(1+r),l[o+2]=e*a,l[o+3]=n,l[o+4]=r,l[o+5]=a}return{renderVertices:l,indices:c}}function D(e,t,n){let r=t.length/n,i=new Uint32Array(r),a=new Uint32Array(r);for(let i=0;i<3;i++){let o=1/0,s=-1/0;for(let t=i;t<e.length;t+=3)o=Math.min(o,e[t]),s=Math.max(s,e[t]);let c=s>o?1023/(s-o):0;for(let s=0;s<r;s++){let r=0;for(let a=0;a<n;a++)r+=e[t[s*n+a]*3+i];let l=Math.round((r/n-o)*c);for(let e=0;e<10;e++)a[s]|=(l>>>e&1)<<e*3+i}}for(let e=0;e<r;e++)i[e]=e;return i.sort((e,t)=>a[e]-a[t])}function ee(e){let t=1;for(;t<e;)t<<=1;return t}function O(e,t=1e3){let n=e.vertexCount,r=e.tetCount,i=e.restPositions,a=e.tets,o=new Float32Array(r*9),s=new Float32Array(r),c=new Float32Array(n),l=new Uint32Array(n),u=0;for(let e=0;e<r;e++){let t=e*4,n=a[t],r=a[t+1],d=a[t+2],f=a[t+3];l[n]++,l[r]++,l[d]++,l[f]++;let p=i[n*3],m=i[n*3+1],h=i[n*3+2],g=i[r*3]-p,_=i[r*3+1]-m,v=i[r*3+2]-h,y=i[d*3]-p,b=i[d*3+1]-m,x=i[d*3+2]-h,S=i[f*3]-p,C=i[f*3+1]-m,w=i[f*3+2]-h,T=b*w-x*C,E=x*S-y*w,D=y*C-b*S,ee=C*v-w*_,O=w*g-S*v,te=S*_-C*g,k=_*x-v*b,A=v*y-g*x,ne=g*b-_*y,re=g*T+_*E+v*D,j=re/6;if(j<=0)throw Error(`Non-positive rest tet volume at tet ${e}: ${j}`);s[e]=j,u+=j;let M=j*.25;c[n]+=M,c[r]+=M,c[d]+=M,c[f]+=M;let N=1/re,P=e*9;o[P]=T*N,o[P+1]=ee*N,o[P+2]=k*N,o[P+3]=E*N,o[P+4]=O*N,o[P+5]=A*N,o[P+6]=D*N,o[P+7]=te*N,o[P+8]=ne*N}let d=new Float32Array(n);for(let e=0;e<n;e++)d[e]=c[e]*t;let f=new Uint32Array(n+1);for(let e=0;e<n;e++)f[e+1]=f[e]+l[e];let p=new Uint32Array(f.subarray(0,n)),m=new Uint32Array(r*4);for(let e=0;e<r;e++){let t=e*4;for(let n=0;n<4;n++){let r=a[t+n];m[p[r]++]=e<<2|n}}let h=new Float64Array(r*6),g=0;for(let e=0;e<r;e++){let t=e*4,r=a[t],i=a[t+1],o=a[t+2],s=a[t+3];h[g++]=r<i?r*n+i:i*n+r,h[g++]=r<o?r*n+o:o*n+r,h[g++]=r<s?r*n+s:s*n+r,h[g++]=i<o?i*n+o:o*n+i,h[g++]=i<s?i*n+s:s*n+i,h[g++]=o<s?o*n+s:s*n+o}let _=te(n,h),v=ee(r*4*2),y=v-1,b=new Uint32Array(v),x=new Uint32Array(v),S=new Uint32Array(v),C=new Uint32Array(v),w=new Uint32Array(v),T=new Uint32Array(v),E=new Uint8Array(v),D=(e,t,n)=>{let r=e,i=t,a=n;if(r>i){let e=r;r=i,i=e}if(i>a){let e=i;i=a,a=e}if(r>i){let e=r;r=i,i=e}let o=(Math.imul(r,73856093)^Math.imul(i,19349663)^Math.imul(a,83492791))>>>0&y;for(;;){if(E[o]===0){E[o]=1,b[o]=r,x[o]=i,S[o]=a,C[o]=e,w[o]=t,T[o]=n;return}if(b[o]===r&&x[o]===i&&S[o]===a){E[o]=2;return}o=o+1&y}};for(let e=0;e<r;e++){let t=e*4,n=a[t],r=a[t+1],i=a[t+2],o=a[t+3];D(n,i,r),D(n,o,i),D(n,r,o),D(r,i,o)}let O=E.reduce((e,t)=>e+Number(t===1),0),A=new Uint32Array(O*3),ne=0;for(let e=0;e<v;e++)E[e]===1&&(A[ne++]=C[e],A[ne++]=w[e],A[ne++]=T[e]);return{scene:`ball`,vertexCount:n,tetCount:r,restPositions:i,tets:a,tetDmInv:o,tetVolume:s,vertexMass:d,vertexVolume:c,vTetRowPtr:f,vTetCorner:m,totalVolume:u,totalMass:u*t,..._,...k(n,A)}}function te(e,t){t.sort();let n=new Uint32Array(e);n.fill(1);let r=0,i=-1;for(let a=0;a<t.length;a++){let o=t[a];if(o!==i){i=o,r++;let t=Math.floor(o/e),a=o-t*e;n[t]++,n[a]++}}let a=new Uint32Array(e+1);for(let t=0;t<e;t++)a[t+1]=a[t]+n[t];let o=a[e],s=new Uint32Array(o),c=new Uint32Array(a.subarray(0,e));for(let t=0;t<e;t++)s[c[t]++]=t;i=-1;for(let n=0;n<t.length;n++){let r=t[n];if(r!==i){i=r;let t=Math.floor(r/e),n=r-t*e;s[c[t]++]=n,s[c[n]++]=t}}for(let t=0;t<e;t++)s.subarray(a[t],a[t+1]).sort();return{graphRowPtr:a,graphSrc:s,graphDirectedEdgeCount:o}}function k(e,t){let n=t.length/3,r=new Uint8Array(e);for(let e of t)r[e]=1;let i=0;for(let t=0;t<e;t++)r[t]&&i++;let a=new Uint32Array(i),o=new Int32Array(e);o.fill(-1);let s=0;for(let t=0;t<e;t++)r[t]&&(a[s]=t,o[t]=s,s++);let c=new Uint32Array(n*3),l=new Uint32Array(i);for(let e=0;e<t.length;e++){let n=o[t[e]];c[e]=n,l[n]++}let u=new Uint32Array(i+1);for(let e=0;e<i;e++)u[e+1]=u[e]+l[e];let d=new Uint32Array(u.subarray(0,i)),f=new Uint32Array(n*3);for(let e=0;e<n;e++){let t=c[e*3],n=c[e*3+1],r=c[e*3+2];f[d[t]++]=e,f[d[n]++]=e,f[d[r]++]=e}let p=ee(n*4),m=p-1,h=new Uint32Array(p),g=new Uint32Array(p),_=new Uint8Array(p),v=new Uint32Array(p),y=new Uint32Array(p),b=new Uint32Array(p),x=new Uint32Array(p),S=(e,t,n)=>{let r=e<t?e:t,i=e<t?t:e,a=(Math.imul(r,73856093)^Math.imul(i,19349663))>>>0&m;for(;;){let e=_[a];if(e===0){h[a]=r,g[a]=i,v[a]=n,y[a]=4294967295,b[a]=4294967295,x[a]=4294967295,_[a]=1;return}if(h[a]===r&&g[a]===i){e===1?y[a]=n:e===2?b[a]=n:e===3&&(x[a]=n),e<4&&(_[a]=e+1);return}a=a+1&m}};for(let e=0;e<n;e++){let t=c[e*3],n=c[e*3+1],r=c[e*3+2];S(t,n,r),S(n,r,t),S(r,t,n)}let C=0,w=new Uint32Array(i);for(let e=0;e<p;e++)_[e]>0&&(C++,w[h[e]]++,w[g[e]]++);let T=new Uint32Array(C*2),E=new Uint32Array(C*2),D=new Uint32Array(C*4),O=new Uint32Array(i+1);for(let e=0;e<i;e++)O[e+1]=O[e]+w[e];let te=new Uint32Array(O.subarray(0,i)),k=new Uint32Array(C*2),A=0;for(let e=0;e<p;e++)if(_[e]>0){let t=h[e],n=g[e];T[A*2]=t,T[A*2+1]=n,E[A*2]=a[t],E[A*2+1]=a[n],D[A*4]=v[e],D[A*4+1]=y[e],D[A*4+2]=b[e],D[A*4+3]=x[e],k[te[t]++]=n,k[te[n]++]=t,A++}for(let e=0;e<i;e++)k.subarray(O[e],O[e+1]).sort();return{surfaceVertexCount:i,surfaceFaceCount:n,surfaceEdgeCount:C,surfaceIds:a,surfaceFacesGlobal:t,surfaceFacesLocal:c,surfaceEdgesGlobal:E,surfaceEdgesLocal:T,surfAdjRowPtr:O,surfAdjNeighbors:k,edgeOppsLocal:D,surfVFaceRowPtr:u,surfVFaceIds:f}}function A(){let e=new Float32Array(8649),t=new Uint32Array(16200),n=0;for(let r=0;r<3;r++){let i=2*f+d+r*u;for(let a=0;a<31;a++){let o=(a/30-.5)*l;for(let s=0;s<31;s++){let c=r*961+a*31+s;e[3*c]=o,e[3*c+1]=i,e[3*c+2]=(s/30-.5)*l,a+1<31&&s+1<31&&(t[n++]=c,t[n++]=c+31+1,t[n++]=c+31,t[n++]=c,t[n++]=c+1,t[n++]=c+31+1)}}}return{scene:`cloth`,...ne(e,t,.003),sphere:E(f,3)}}function ne(e,t,n,r=.4){let i=e.length/3,a=k(i,t),{surfaceEdgesGlobal:o,edgeOppsLocal:s}=a,c=t.length/3,l=a.surfaceEdgeCount,u=0;for(let e=0;e<l;e++)s[4*e+1]!==4294967295&&u++;let d=c+u,f=new Uint32Array(d*4),p=new Float32Array(d),m=new Float32Array(c*4),h=new Float32Array(i),g=new Uint32Array(i),_=new Float64Array(l),v=0;for(let n=0;n<c;n++){let i=t[3*n],a=t[3*n+1],o=t[3*n+2],s=e[3*a]-e[3*i],c=e[3*a+1]-e[3*i+1],l=e[3*a+2]-e[3*i+2],u=e[3*o]-e[3*i],d=e[3*o+1]-e[3*i+1],_=e[3*o+2]-e[3*i+2],y=Math.hypot(s,c,l),b=(s*u+c*d+l*_)/y,x=Math.hypot(c*_-l*d,l*u-s*_,s*d-c*u)/y,S=.5*y*x,C=4*n;m[C]=1/y,m[C+1]=0,m[C+2]=-b/(y*x),m[C+3]=1/x;let w=4*v;f[w]=i,f[w+1]=a,f[w+2]=o,f[w+3]=i,p[v]=S,v++,g[i]++,g[a]++,g[o]++;let T=r*S/3;h[i]+=T,h[a]+=T,h[o]+=T}for(let t=0;t<l;t++){let r=o[2*t],c=o[2*t+1];if(_[t]=r*i+c,s[4*t+1]===4294967295)continue;let l=Math.hypot(e[3*r]-e[3*c],e[3*r+1]-e[3*c+1],e[3*r+2]-e[3*c+2]),u=a.surfaceIds[s[4*t]],d=a.surfaceIds[s[4*t+1]],m=4*v;f[m]=u,f[m+1]=d,f[m+2]=r,f[m+3]=c,p[v]=n*l,v++,g[u]++,g[d]++,g[r]++,g[c]++}let y=new Uint32Array(i+1);for(let e=0;e<i;e++)y[e+1]=y[e]+g[e];let b=new Uint32Array(y.subarray(0,i)),x=new Uint32Array(y[i]);for(let e=0;e<d;e++){let t=4*e,n=e<c?3:4;for(let e=0;e<n;e++){let n=f[t+e];x[b[n]++]=t+e}}return{vertexCount:i,restPositions:e,vertexMass:h,tetCount:0,shell:{indices:f,inverseRest:m,weights:p,rowPtr:y,corners:x},...a,...te(i,_)}}function re(){let e=g,t=y,n=v,r=[{normal:[0,1,0],corners:[[-e,t,-n],[-e,t,n],[e,t,n],[e,t,-n]]},{normal:[0,-1,0],corners:[[-e,0,-n],[e,0,-n],[e,0,n],[-e,0,n]]},{normal:[0,0,1],corners:[[-e,0,n],[e,0,n],[e,t,n],[-e,t,n]]},{normal:[0,0,-1],corners:[[e,0,-n],[-e,0,-n],[-e,t,-n],[e,t,-n]]},{normal:[1,0,0],corners:[[e,0,n],[e,0,-n],[e,t,-n],[e,t,n]]},{normal:[-1,0,0],corners:[[-e,0,-n],[-e,0,n],[-e,t,n],[-e,t,-n]]}],i=new Float32Array(r.length*4*6),a=new Uint16Array(r.length*6),o=0,s=0;for(let e=0;e<r.length;e++){let{normal:t,corners:n}=r[e],c=e*4;for(let e=0;e<4;e++){let r=n[e];i[o++]=r[0],i[o++]=r[1],i[o++]=r[2],i[o++]=t[0],i[o++]=t[1],i[o++]=t[2]}a[s++]=c,a[s++]=c+1,a[s++]=c+2,a[s++]=c,a[s++]=c+2,a[s++]=c+3}return{renderVertices:i,indices:a}}async function j(e,t){let n=await o(e,t);if(n.byteLength<16)throw Error(`Truncated manipulation scene asset`);let[r,i,a,s]=new Uint32Array(n,0,4),c=16+a*12+s*6;if(r!==1313686606||i!==1||!a||!s||n.byteLength!==c)throw Error(`Invalid manipulation scene asset`);let l=new Float32Array(n,16,a*3).slice(),u=new Uint16Array(n,16+a*12,s*3),d=new Uint32Array(u.length);for(let e=0;e<u.length;e++)d[e]=u[e];return{scene:`manipulation`,...ne(l,d,.001*Math.sqrt(a/6436)),table:re()}}var M=`
struct SimUniforms {
    vertexCount: u32,
    tetCount: u32,
    surfVertexCount: u32,
    surfFaceCount: u32,

    surfEdgeCount: u32,
    maxVtPairs: u32,
    maxEePairs: u32,
    numPoolGroups: u32,

    dt: f32,
    invDt2: f32,
    gravity: f32,
    mu: f32,

    lam: f32,
    alpha: f32,
    bodyRadius: f32,
    bodyStiffness: f32,

    clothRadius: f32,
    clothStiffness: f32,
    friction: f32,
    frictionEps: f32,

    queryRadius: f32,
    restExclRadius: f32,
    datGamma: f32,
    datRadius: f32,

    edgeParallelEps: f32,
    groundHalfX: f32,
    groundHalfY: f32,
    groundHalfZ: f32,

    grabVertex: u32,
    grabStiffness: f32,
    grabRadius: f32,
    sphereRadius: f32,

    grabTargetX: f32,
    grabTargetY: f32,
    grabTargetZ: f32,
    sphereTurn: f32,

    maxContribs: u32,
    wgRefit: u32,
    bodyFriction: f32,
    topologicalRings: u32,

    massDamping: f32,
    relDamping: f32,
    sleepSpeed: f32,
    sleepFactor: f32,
};

struct SimScalars {
    _reservedPeak: u32,
    gradRms: f32,
    gradNormSq: f32,
    _pad0: u32,

    logScaleX: f32,
    logScaleY: f32,
    logScaleZ: f32,
    _pad1: u32,

    newLogScaleX: f32,
    newLogScaleY: f32,
    newLogScaleZ: f32,
    _pad2: u32,

    vtCount: atomic<u32>,
    eeCount: atomic<u32>,
    refreshFlag: atomic<u32>,
    predictorActive: u32,

    contribCount: atomic<u32>,
    contribOverflow: atomic<u32>,
    _res2: u32,
    _res3: u32,

    invertedTets: atomic<u32>,
    lowestYU32: atomic<u32>,
    maxSpeedSqU32: atomic<u32>,
    detectCount: atomic<u32>,

    vtOverflow: atomic<u32>,
    eeOverflow: atomic<u32>,
    _pad3: u32,
    _pad4: u32,
};

fn lengthSq(v: vec3<f32>) -> f32 {
    return dot(v, v);
}

fn maxComp(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

fn floatToOrderedU32(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (bits & 0x80000000u) != 0u);
    return bits ^ mask;
}
`,N=`
struct TriClosestResult {
    closest: vec3<f32>,
    bary: vec3<f32>,
};

fn thinTriangleClosestPoint(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosestResult {
    var closest = a;
    var bary = vec3<f32>(1.0, 0.0, 0.0);
    var best = dot(p - a, p - a);
    let ab = b - a;
    let ac = c - a;
    let normal = cross(ab, ac);
    let areaSq = dot(normal, normal);
    if (areaSq > 0.0) {
        let v = dot(cross(p - a, ac), normal) / areaSq;
        let w = dot(cross(ab, p - a), normal) / areaSq;
        let u = 1.0 - v - w;
        if (u >= 0.0 && v >= 0.0 && w >= 0.0) {
            closest = a + v * ab + w * ac;
            bary = vec3<f32>(u, v, w);
            best = dot(p - closest, p - closest);
        }
    }
    for (var edge: u32 = 0u; edge < 3u; edge = edge + 1u) {
        var s = a;
        var e = b;
        var sId = 0u;
        var eId = 1u;
        if (edge == 1u) {
            s = a; e = c; sId = 0u; eId = 2u;
        } else if (edge == 2u) {
            s = b; e = c; sId = 1u; eId = 2u;
        }
        let dir = e - s;
        let sq = dot(dir, dir);
        var t = 0.0;
        if (sq > 0.0) {
            t = clamp(dot(p - s, dir) / sq, 0.0, 1.0);
        }
        let pt = s + t * dir;
        let d = dot(p - pt, p - pt);
        if (d < best) {
            best = d;
            closest = pt;
            var nb = vec3<f32>(0.0);
            nb[sId] = 1.0 - t;
            nb[eId] = t;
            bary = nb;
        }
    }
    return TriClosestResult(closest, bary);
}

fn triangleClosestPoint(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, p: vec3<f32>) -> TriClosestResult {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let edgeSq = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
    let cr = cross(ab, ac);
    if (dot(cr, cr) <= 1.0e-6 * edgeSq * edgeSq) {
        return thinTriangleClosestPoint(a, b, c, p);
    }

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return TriClosestResult(a, vec3<f32>(1.0, 0.0, 0.0));
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return TriClosestResult(b, vec3<f32>(0.0, 1.0, 0.0));
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return TriClosestResult(c, vec3<f32>(0.0, 0.0, 1.0));
    }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return TriClosestResult(a + v * ab, vec3<f32>(1.0 - v, v, 0.0));
    }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let v = d2 / (d2 - d6);
        return TriClosestResult(a + v * ac, vec3<f32>(1.0 - v, 0.0, v));
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return TriClosestResult(b + v * (c - b), vec3<f32>(0.0, 1.0 - v, v));
    }

    if (va < 0.0 || vb < 0.0 || vc < 0.0 || (va + vb + vc) <= 0.0) {
        return thinTriangleClosestPoint(a, b, c, p);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    return TriClosestResult(a + v * ab + w * ac, vec3<f32>(1.0 - v - w, v, w));
}

fn diffProduct(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

// Returns vec3(s, t, distanceSq) matching wp.closest_point_edge_edge (avoids sqrt)
fn closestPointEdgeEdge(
    p0: vec3<f32>,
    p1: vec3<f32>,
    q0: vec3<f32>,
    q1: vec3<f32>,
    eps: f32,
) -> vec3<f32> {
    let u = p1 - p0;
    let v = q1 - q0;
    let r = p0 - q0;
    let a = dot(u, u);
    let e = dot(v, v);
    let f = dot(v, r);
    let c = dot(u, r);
    let b = dot(u, v);

    var s = 0.0;
    var t = 0.0;
    if (a <= eps && e <= eps) {
        s = 0.0;
        t = 0.0;
    } else if (a <= eps) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else if (e <= eps) {
        t = 0.0;
        s = clamp(-c / a, 0.0, 1.0);
    } else {
        let denom = diffProduct(a, e, b, b);
        if (denom > 0.0) {
            s = clamp(diffProduct(b, f, c, e) / denom, 0.0, 1.0);
        } else {
            s = 0.0;
        }
        t = (b * s + f) / e;
        if (t < 0.0) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else if (t > 1.0) {
            t = 1.0;
            s = clamp((b - c) / a, 0.0, 1.0);
        }
    }
    let sep = (p0 + s * u) - (q0 + t * v);
    return vec3<f32>(s, t, dot(sep, sep));
}

// Cubic contact potential matching leco/_src/solver/contact.py (body/cloth_contact_potential == "cubic")
fn contactLoadCubic(distance: f32, radius: f32, stiffness: f32) -> f32 {
    let pen = max(radius - distance, 0.0);
    return stiffness * (pen / radius) * pen;
}

// Smoothed Coulomb friction slip gradient matching leco/_src/solver/friction.py
fn frictionGradient(relative: vec3<f32>, normal: vec3<f32>, load: f32, eps: f32) -> vec3<f32> {
    if (load <= 0.0) {
        return vec3<f32>(0.0);
    }
    let tangent = relative - dot(relative, normal) * normal;
    let dist = length(tangent);
    if (dist <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ratio = min(dist / eps, 1.0);
    let deriv = select(load, load * ratio * (2.0 - ratio), dist < eps);
    var grad = deriv * (tangent / dist);
    grad -= dot(grad, normal) * normal;
    return grad;
}
`,P=8,ie=2336,F=`
struct Bounds { lo: vec3<f32>, hi: vec3<f32> };
// Keep the three levels dense: every query scans roots, only nearby roots need leaves.
fn clusterCount(faces: u32, edges: u32) -> u32 {
    return (faces + 63u) / 64u + (edges + 63u) / 64u;
}
fn leafBase(cluster: u32, total: u32) -> u32 { return total + 8u * cluster; }
fn primitiveBase(cluster: u32, total: u32) -> u32 { return 9u * total + 64u * cluster; }
`,I=`
${M}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read_write> indirect: array<u32>;
@group(0) @binding(3) var<storage, read_write> predRefitIndirect: array<u32>;

fn setIndirect(slot: u32, x: u32) {
    let o = slot * 4u;
    indirect[o] = x;
    indirect[o + 1u] = 1u;
    indirect[o + 2u] = 1u;
    indirect[o + 3u] = 0u;
}

fn writePairDispatch() {
    let vt = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let ee = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let vtWg = min((vt + 127u) / 128u, 32768u);
    let eeWg = min((ee + 127u) / 128u, 32768u);
    setIndirect(0u, vtWg);
    setIndirect(1u, eeWg);
    let isActive = scalars.predictorActive != 0u;
    setIndirect(2u, select(0u, (u.vertexCount + 63u) / 64u, isActive));
    setIndirect(3u, select(0u, vtWg, isActive));
    setIndirect(4u, select(0u, eeWg, isActive));
    predRefitIndirect[0] = select(0u, u.wgRefit, isActive);
    predRefitIndirect[1] = 1u;
    predRefitIndirect[2] = 1u;
    predRefitIndirect[3] = 0u;
}

@compute @workgroup_size(1)
fn update_pair_dispatch() {
    writePairDispatch();
}

@compute @workgroup_size(1)
fn end_predictor_cycle() {
    if (atomicLoad(&scalars.refreshFlag) == 0u) {
        scalars.predictorActive = 0u;
    }
    writePairDispatch();
}
`,ae=`
${M}
${F}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> positions: array<f32>;
@group(0) @binding(3) var<storage, read_write> snapshot: array<f32>;
@group(0) @binding(4) var<storage, read> faces: array<u32>;
@group(0) @binding(5) var<storage, read> edges: array<u32>;
@group(0) @binding(6) var<storage, read> order: array<u32>;
@group(0) @binding(7) var<storage, read_write> bounds: array<Bounds>;
@group(0) @binding(8) var<storage, read_write> dispatch: array<vec4<u32>>;

var<workgroup> refresh: u32;
var<workgroup> lows: array<vec3<f32>, 64>;
var<workgroup> highs: array<vec3<f32>, 64>;

fn readVertex(vertex: u32) -> vec3<f32> {
    let i = vertex * 3u;
    return vec3<f32>(positions[i], positions[i + 1u], positions[i + 2u]);
}

@compute @workgroup_size(64)
fn refit_snapshot(@builtin(workgroup_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        refresh = atomicLoad(&scalars.refreshFlag);
        if (gid.x == 0u) {
            // A cached snapshot needs no query threads. Keep stale pair counts available for DAT.
            let vt = (u.surfVertexCount * ${P}u + 63u) / 64u;
            let ee = (u.surfEdgeCount * ${P}u + 63u) / 64u;
            dispatch[5] = vec4<u32>(select(0u, vt, refresh != 0u), 1u, 1u, 0u);
            dispatch[6] = vec4<u32>(select(0u, ee, refresh != 0u), 1u, 1u, 0u);
        }
    }
    if (workgroupUniformLoad(&refresh) == 0u) { return; }

    let vertex = gid.x * 64u + lane;
    if (vertex == 0u) {
        atomicAdd(&scalars.detectCount, 1u);
        atomicStore(&scalars.vtCount, 0u);
        atomicStore(&scalars.eeCount, 0u);
    }
    if (vertex < u.vertexCount) {
        let i = vertex * 3u;
        snapshot[i] = positions[i];
        snapshot[i + 1u] = positions[i + 1u];
        snapshot[i + 2u] = positions[i + 2u];
    }
    let faceGroups = (u.surfFaceCount + 63u) / 64u;
    if (gid.x >= faceGroups + (u.surfEdgeCount + 63u) / 64u) { return; }

    // Invalid lanes contribute an empty box to the reduction.
    var lo = vec3<f32>(3.402823e38);
    var hi = -lo;
    if (gid.x < faceGroups) {
        if (vertex < u.surfFaceCount) {
            let i = order[vertex] * 3u;
            let a = readVertex(faces[i]);
            let b = readVertex(faces[i + 1u]);
            let c = readVertex(faces[i + 2u]);
            lo = min(a, min(b, c));
            hi = max(a, max(b, c));
        }
    } else {
        let slot = (gid.x - faceGroups) * 64u + lane;
        if (slot < u.surfEdgeCount) {
            let i = order[u.surfFaceCount + slot] * 2u;
            let a = readVertex(edges[i]);
            let b = readVertex(edges[i + 1u]);
            lo = min(a, b);
            hi = max(a, b);
        }
    }
    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    bounds[primitiveBase(gid.x, total) + lane] = Bounds(lo, hi);
    lows[lane] = lo;
    highs[lane] = hi;
    workgroupBarrier();
    for (var stride = 1u; stride < 64u; stride *= 2u) {
        if ((lane % (stride * 2u)) == 0u) {
            lows[lane] = min(lows[lane], lows[lane + stride]);
            highs[lane] = max(highs[lane], highs[lane + stride]);
            if (stride == 4u) {
                bounds[leafBase(gid.x, total) + lane / 8u] = Bounds(lows[lane], highs[lane]);
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        bounds[gid.x] = Bounds(lows[0], highs[0]);
    }
}
`,oe=`
${M}
${N}
${F}
const QUERY_LANES: u32 = ${P}u;
struct TopoOffsets {
    surfaceIdsOff: u32,
    facesLocalOff: u32,
    edgesLocalOff: u32,
    surfAdjRowPtrOff: u32,
    surfAdjNeighborsOff: u32,
    edgeOppsLocalOff: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<uniform> topo: TopoOffsets;
@group(0) @binding(2) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> pos: array<f32>;
@group(0) @binding(4) var<storage, read> restPos: array<f32>;
@group(0) @binding(5) var<storage, read> topoU32: array<u32>;
@group(0) @binding(6) var<storage, read> bounds: array<Bounds>;
@group(0) @binding(7) var<storage, read> sortedPrims: array<u32>;
@group(1) @binding(0) var<storage, read_write> pairFirst: array<u32>;
@group(1) @binding(1) var<storage, read_write> pairSecond: array<u32>;

fn readPos(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

fn boxDistanceSq(lo: vec3<f32>, hi: vec3<f32>, box: Bounds) -> f32 {
    let gap = max(max(lo - box.hi, box.lo - hi), vec3<f32>(0.0));
    return dot(gap, gap);
}

fn readRest(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(restPos[o], restPos[o + 1u], restPos[o + 2u]);
}

struct NeighborRow {
    begin: u32, end: u32, lowest: u32, highest: u32,
};

fn neighborRow(vertex: u32) -> NeighborRow {
    // Every surface vertex belongs to a face. Its sorted adjacency row is nonempty.
    let begin = topo.surfAdjNeighborsOff + topoU32[topo.surfAdjRowPtrOff + vertex];
    let end = topo.surfAdjNeighborsOff + topoU32[topo.surfAdjRowPtrOff + vertex + 1u];
    return NeighborRow(begin, end, topoU32[begin], topoU32[end - 1u]);
}

fn isSurfNeighbor(row: NeighborRow, targetVertex: u32) -> bool {
    if (targetVertex < row.lowest || targetVertex > row.highest) { return false; }
    for (var k = row.begin; k < row.end; k++) {
        let neighbor = topoU32[k];
        if (neighbor >= targetVertex) { return neighbor == targetVertex; }
    }
    return false;
}

@compute @workgroup_size(64)
fn query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((gid.x / QUERY_LANES) >= u.surfVertexCount) {
        return;
    }
    let sv = sortedPrims[u.surfFaceCount + u.surfEdgeCount + (gid.x / QUERY_LANES)];
    let neighbors = neighborRow(sv);
    let gv = topoU32[topo.surfaceIdsOff + sv];
    let p = readPos(gv);
    if (!(abs(p.x) < 1.0e4 && abs(p.y) < 1.0e4 && abs(p.z) < 1.0e4)) {
        return;
    }
    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    let radius = u.queryRadius;
    let radiusSq = radius * radius;
    let restExclSq = u.restExclRadius * u.restExclRadius;
    let aabbCutSq = (radius + 1.0e-6) * (radius + 1.0e-6);

    for (var group = gid.x % QUERY_LANES; group < (u.surfFaceCount + 63u) / 64u; group += QUERY_LANES) {
        if (boxDistanceSq(p, p, bounds[group]) > aabbCutSq) { continue; }
        for (var leaf = 0u; leaf < 8u; leaf++) {
            if (boxDistanceSq(p, p, bounds[leafBase(group, total) + leaf]) > aabbCutSq) { continue; }
            let begin = group * 64u + leaf * 8u;
            let end = min(begin + 8u, u.surfFaceCount);
            var hits = 0u;
            for (var slot = begin; slot < end; slot++) {
                if (boxDistanceSq(p, p, bounds[primitiveBase(group, total) + slot % 64u]) > aabbCutSq) { continue; }
                let face = sortedPrims[slot];
                let fo = topo.facesLocalOff + face * 3u;
                let la = topoU32[fo];
                let lb = topoU32[fo + 1u];
                let lc = topoU32[fo + 2u];
                if (sv == la || sv == lb || sv == lc) {
                    continue;
                }
                // Apply cheap 2-ring topological filter before reading positions & running closest-point math
                if (u.topologicalRings > 1u && (isSurfNeighbor(neighbors, la) || isSurfNeighbor(neighbors, lb) || isSurfNeighbor(neighbors, lc))) {
                    continue;
                }
                let ga = topoU32[topo.surfaceIdsOff + la];
                let gb = topoU32[topo.surfaceIdsOff + lb];
                let gc = topoU32[topo.surfaceIdsOff + lc];
                let a = readPos(ga);
                let b = readPos(gb);
                let c = readPos(gc);

                let tc = triangleClosestPoint(a, b, c, p);
                let diff = tc.closest - p;
                if (dot(diff, diff) >= radiusSq) {
                    continue;
                }
                // Rest-pose exclusion
                if (u.restExclRadius > 0.0) {
                    let rp = readRest(gv);
                    let rtc = triangleClosestPoint(readRest(ga), readRest(gb), readRest(gc), rp);
                    let rdiff = rtc.closest - rp;
                    if (dot(rdiff, rdiff) < restExclSq) {
                        continue;
                    }
                }
                hits |= 1u << (slot - begin);
            }
            if (hits == 0u) { continue; }
            let count = countOneBits(hits);
            var dst = atomicAdd(&scalars.vtCount, count);
            if (dst + count > u.maxVtPairs) { atomicStore(&scalars.vtOverflow, 1u); }
            while (hits != 0u && dst < u.maxVtPairs) {
                pairFirst[dst] = gv;
                pairSecond[dst] = sortedPrims[begin + firstTrailingBit(hits)];
                hits &= hits - 1u;
                dst++;
            }
        }
    }
}

fn oppositeOf(edge: u32, a: u32, b: u32) -> bool {
    let base = topo.edgeOppsLocalOff + edge * 4u;
    let opposite = vec4<u32>(topoU32[base], topoU32[base + 1u], topoU32[base + 2u], topoU32[base + 3u]);
    return any(opposite == vec4<u32>(a)) || any(opposite == vec4<u32>(b));
}

fn edgeWithinRadiusSq(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>, radiusSq: f32) -> bool {
    return closestPointEdgeEdge(a, b, c, d, u.edgeParallelEps).z < radiusSq;
}

@compute @workgroup_size(64)
fn query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((gid.x / QUERY_LANES) >= u.surfEdgeCount) {
        return;
    }
    let sourceSlot = gid.x / QUERY_LANES;
    let e = sortedPrims[u.surfFaceCount + sourceSlot];
    let eo = topo.edgesLocalOff + e * 2u;
    let lu0 = topoU32[eo];
    let lu1 = topoU32[eo + 1u];
    let firstNeighbors = neighborRow(lu0);
    let secondNeighbors = neighborRow(lu1);
    let gu0 = topoU32[topo.surfaceIdsOff + lu0];
    let gu1 = topoU32[topo.surfaceIdsOff + lu1];
    let p0 = readPos(gu0);
    let p1 = readPos(gu1);
    let sourceValid = all(abs(p0) < vec3<f32>(1e4)) && all(abs(p1) < vec3<f32>(1e4));

    let total = clusterCount(u.surfFaceCount, u.surfEdgeCount);
    let radius = u.queryRadius;
    let radiusSq = radius * radius;
    let restExclSq = u.restExclRadius * u.restExclRadius;
    let aabbCutSq = (radius + 1.0e-6) * (radius + 1.0e-6);
    let loE = min(p0, p1);
    let hiE = max(p0, p1);

    // Visit each unordered pair once in the spatially sorted edge array.
    for (var group = sourceSlot / 64u + gid.x % QUERY_LANES; group < (u.surfEdgeCount + 63u) / 64u; group += QUERY_LANES) {
        let cluster = group + (u.surfFaceCount + 63u) / 64u;
        if (boxDistanceSq(loE, hiE, bounds[cluster]) > aabbCutSq) { continue; }
        for (var leaf = 0u; leaf < 8u; leaf++) {
            if (boxDistanceSq(loE, hiE, bounds[leafBase(cluster, total) + leaf]) > aabbCutSq) { continue; }
            let begin = group * 64u + leaf * 8u;
            let end = min(begin + 8u, u.surfEdgeCount);
            var forwardHits = 0u;
            var reverseHits = 0u;
            for (var slot = max(begin, sourceSlot + 1u); slot < end; slot++) {
                if (boxDistanceSq(loE, hiE, bounds[primitiveBase(cluster, total) + slot % 64u]) > aabbCutSq) { continue; }
                let other = sortedPrims[u.surfFaceCount + slot];
                let oeo = topo.edgesLocalOff + other * 2u;
                let lv0 = topoU32[oeo];
                let lv1 = topoU32[oeo + 1u];
                if (lu0 == lv0 || lu0 == lv1 || lu1 == lv0 || lu1 == lv1) {
                    continue;
                }
                // Apply cheap 2-ring topological & opposite-vertex filter before edge distance math
                var allowFwd = sourceValid;
                var allowRev = true;
                if (u.topologicalRings > 1u && (isSurfNeighbor(firstNeighbors, lv0) || isSurfNeighbor(firstNeighbors, lv1)
                    || isSurfNeighbor(secondNeighbors, lv0) || isSurfNeighbor(secondNeighbors, lv1))) {
                    allowFwd = allowFwd && oppositeOf(other, lu0, lu1);
                    allowRev = allowRev && oppositeOf(e, lv0, lv1);
                    if (!allowFwd && !allowRev) { continue; }
                }
                let gv0 = topoU32[topo.surfaceIdsOff + lv0];
                let gv1 = topoU32[topo.surfaceIdsOff + lv1];
                let q0 = readPos(gv0);
                let q1 = readPos(gv1);

                // The narrow phase is directed: nearly parallel edges can choose different
                // closest features, and the opposite-vertex exemption is directional too.
                var forward = allowFwd && edgeWithinRadiusSq(p0, p1, q0, q1, radiusSq);
                var reverse = allowRev && all(abs(q0) < vec3<f32>(1e4)) && all(abs(q1) < vec3<f32>(1e4))
                    && edgeWithinRadiusSq(q0, q1, p0, p1, radiusSq);
                if (!forward && !reverse) { continue; }
                if (u.restExclRadius > 0.0) {
                    let a = readRest(gu0); let b = readRest(gu1);
                    let c = readRest(gv0); let d = readRest(gv1);
                    forward = forward && !edgeWithinRadiusSq(a, b, c, d, restExclSq);
                    reverse = reverse && !edgeWithinRadiusSq(c, d, a, b, restExclSq);
                }
                let bit = 1u << (slot - begin);
                forwardHits |= select(0u, bit, forward);
                reverseHits |= select(0u, bit, reverse);
            }
            var hits = forwardHits | reverseHits;
            if (hits == 0u) { continue; }
            // All accepted directions in this eight-edge leaf share one global reservation.
            let count = countOneBits(forwardHits) + countOneBits(reverseHits);
            var dst = atomicAdd(&scalars.eeCount, count);
            if (dst + count > u.maxEePairs) { atomicStore(&scalars.eeOverflow, 1u); }
            while (hits != 0u) {
                let offset = firstTrailingBit(hits);
                let bit = 1u << offset;
                let other = sortedPrims[u.surfFaceCount + begin + offset];
                if ((forwardHits & bit) != 0u && dst < u.maxEePairs) {
                    pairFirst[dst] = e;
                    pairSecond[dst] = other;
                    dst++;
                }
                if ((reverseHits & bit) != 0u && dst < u.maxEePairs) {
                    pairFirst[dst] = other;
                    pairSecond[dst] = e;
                    dst++;
                }
                hits &= hits - 1u;
            }
        }
    }
}
`,L=`
const SMALL_LENGTH_EPS: f32 = 1.0e-9;
const DAT_SEPARATION_EPS: f32 = 1.0e-6;
const FLOAT32_EPS: f32 = 1.1920929e-7;
const DAT_ULP_FACTOR: f32 = 4.0;

fn datSeparationEpsilon(coordScale: f32) -> f32 {
    return max(DAT_SEPARATION_EPS, DAT_ULP_FACTOR * FLOAT32_EPS * coordScale);
}

struct SepCert {
    valid: bool,
    n: vec3<f32>,
    softSupport: vec3<f32>,
    rigidSupport: vec3<f32>,
    gap: f32,
};

fn certifyPairSeparator(
    rawN: vec3<f32>,
    softV: mat3x3<f32>,
    softCount: u32,
    rigidV: mat3x3<f32>,
    rigidCount: u32,
) -> SepCert {
    let len = length(rawN);
    if (len <= SMALL_LENGTH_EPS) {
        return SepCert(false, vec3<f32>(0.0), softV[0], rigidV[0], 0.0);
    }
    let n = rawN / len;
    let origin = rigidV[0];
    var softSup = softV[0];
    var softProj = dot(n, softV[0] - origin);
    for (var i: u32 = 1u; i < softCount; i = i + 1u) {
        let v = softV[i];
        let proj = dot(n, v - origin);
        if (proj < softProj) {
            softProj = proj;
            softSup = v;
        }
    }
    var rigidSup = rigidV[0];
    var rigidProj = 0.0;
    for (var i: u32 = 1u; i < rigidCount; i = i + 1u) {
        let v = rigidV[i];
        let proj = dot(n, v - origin);
        if (proj > rigidProj) {
            rigidProj = proj;
            rigidSup = v;
        }
    }
    let gap = softProj - rigidProj;
    return SepCert(gap > 0.0, n, softSup, rigidSup, gap);
}

fn certifyUnorientedSeparator(
    axis: vec3<f32>,
    posV: mat3x3<f32>,
    posCount: u32,
    negV: mat3x3<f32>,
    negCount: u32,
) -> SepCert {
    let c1 = certifyPairSeparator(axis, posV, posCount, negV, negCount);
    if (c1.valid) {
        return c1;
    }
    return certifyPairSeparator(-axis, posV, posCount, negV, negCount);
}

fn normalizedFeatureCross(first: vec3<f32>, second: vec3<f32>) -> vec3<f32> {
    let l1 = dot(first, first);
    let l2 = dot(second, second);
    let eps2 = SMALL_LENGTH_EPS * SMALL_LENGTH_EPS;
    if (l1 <= eps2 || l2 <= eps2) {
        return vec3<f32>(0.0);
    }
    let cr = cross(first, second);
    let cr2 = dot(cr, cr);
    if (cr2 <= 1.0e-8 * l1 * l2) {
        return vec3<f32>(0.0);
    }
    return cr / sqrt(cr2);
}

fn closestPointOnSegmentStable(pt: vec3<f32>, segA: vec3<f32>, segB: vec3<f32>) -> vec3<f32> {
    let dir = segB - segA;
    let l2 = dot(dir, dir);
    if (l2 <= SMALL_LENGTH_EPS * SMALL_LENGTH_EPS) {
        return segA;
    }
    if (dot(pt - segA, pt - segA) <= dot(pt - segB, pt - segB)) {
        let t = clamp(dot(pt - segA, dir) / l2, 0.0, 1.0);
        return segA + t * dir;
    }
    let rdir = -dir;
    let t = clamp(dot(pt - segB, rdir) / l2, 0.0, 1.0);
    return segB + t * rdir;
}

fn findVTSeparator(
    vertex: vec3<f32>,
    ta: vec3<f32>,
    tb: vec3<f32>,
    tc: vec3<f32>,
    sepEps: f32,
) -> SepCert {
    let vPrim = mat3x3<f32>(vertex, vec3<f32>(0.0), vec3<f32>(0.0));
    let tri = mat3x3<f32>(ta, tb, tc);
    let cp = triangleClosestPoint(ta, tb, tc, vertex);
    let closestAxis = vertex - cp.closest;
    if (length(closestAxis) >= 2.0 * sepEps) {
        let cert = certifyPairSeparator(closestAxis, vPrim, 1u, tri, 3u);
        if (cert.valid && cert.gap >= 2.0 * sepEps) {
            return cert;
        }
    }
    let faceAxis = normalizedFeatureCross(tb - ta, tc - ta);
    var best = SepCert(false, vec3<f32>(0.0), vertex, ta, 0.0);
    for (var ci: u32 = 0u; ci < 5u; ci = ci + 1u) {
        var candAxis = closestAxis;
        if (ci == 1u) {
            candAxis = faceAxis;
        } else if (ci == 2u) {
            candAxis = cross(faceAxis, tb - ta);
        } else if (ci == 3u) {
            candAxis = cross(faceAxis, tc - ta);
        } else if (ci == 4u) {
            candAxis = cross(faceAxis, tc - tb);
        }
        let cert = certifyUnorientedSeparator(candAxis, vPrim, 1u, tri, 3u);
        if (cert.valid && (!best.valid || cert.gap > best.gap)) {
            best = cert;
        }
    }
    return best;
}

fn findEESeparator(
    e0a: vec3<f32>,
    e0b: vec3<f32>,
    e1a: vec3<f32>,
    e1b: vec3<f32>,
    sepEps: f32,
) -> SepCert {
    let e0V = mat3x3<f32>(e0a, e0b, vec3<f32>(0.0));
    let e1V = mat3x3<f32>(e1a, e1b, vec3<f32>(0.0));
    let edge0 = e0b - e0a;
    let edge1 = e1b - e1a;
    let ee = closestPointEdgeEdge(e0a, e0b, e1a, e1b, SMALL_LENGTH_EPS * SMALL_LENGTH_EPS);
    let genAxis = (e0a + ee.x * edge0) - (e1a + ee.y * edge1);

    var best = certifyUnorientedSeparator(genAxis, e0V, 2u, e1V, 2u);
    if (best.valid && best.gap >= 2.0 * sepEps) {
        return best;
    }

    let e0Len2 = dot(edge0, edge0);
    let e1Len2 = dot(edge1, edge1);
    let eps2 = SMALL_LENGTH_EPS * SMALL_LENGTH_EPS;
    let edgeCross = normalizedFeatureCross(edge1, edge0);

    for (var ci: u32 = 1u; ci < 8u; ci = ci + 1u) {
        var candAxis = edgeCross;
        if (ci == 2u) {
            candAxis = e0a - closestPointOnSegmentStable(e0a, e1a, e1b);
        } else if (ci == 3u) {
            candAxis = e0b - closestPointOnSegmentStable(e0b, e1a, e1b);
        } else if (ci == 4u) {
            candAxis = closestPointOnSegmentStable(e1a, e0a, e0b) - e1a;
        } else if (ci == 5u) {
            candAxis = closestPointOnSegmentStable(e1b, e0a, e0b) - e1b;
        } else if (ci == 6u) {
            candAxis = select(vec3<f32>(0.0), genAxis - (dot(genAxis, edge0) / e0Len2) * edge0, e0Len2 > eps2);
        } else if (ci == 7u) {
            candAxis = select(vec3<f32>(0.0), genAxis - (dot(genAxis, edge1) / e1Len2) * edge1, e1Len2 > eps2);
        }
        let cert = certifyUnorientedSeparator(candAxis, e0V, 2u, e1V, 2u);
        if (cert.valid && (!best.valid || cert.gap > best.gap)) {
            best = cert;
        }
    }
    return best;
}

fn placeDatDivisionPlane(
    n: vec3<f32>,
    negSupport: vec3<f32>,
    gap: f32,
    posApproach: f32,
    negApproach: f32,
    sepEps: f32,
) -> vec3<f32> {
    var lmbd = 0.5;
    if (gap >= 2.0 * sepEps) {
        let total = posApproach + negApproach;
        if (total > 0.0) {
            lmbd = negApproach / total;
        }
        let minFrac = max(0.05, sepEps / gap);
        lmbd = clamp(lmbd, minFrac, 1.0 - minFrac);
    }
    return negSupport + (lmbd * gap) * n;
}

fn planarTruncationT(
    v: vec3<f32>,
    dv: vec3<f32>,
    n: vec3<f32>,
    d: vec3<f32>,
    gammaR: f32,
    minSignedDist: f32,
) -> f32 {
    let s0 = dot(n, v - d) - minSignedDist;
    let nd = dot(n, dv);
    let s1 = s0 + nd;
    if (s0 < 0.0) {
        return select(0.0, 1.0, s1 >= s0);
    }
    if (s1 >= 0.0) {
        return 1.0;
    }
    let t = s0 / (s0 - s1);
    return clamp(t * gammaR, 0.0, 1.0);
}
`,R=`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> snapshotRef: array<f32>;
@group(0) @binding(3) var<storage, read> originPos: array<f32>;
@group(0) @binding(4) var<storage, read> proposedPos: array<f32>;
@group(0) @binding(5) var<storage, read_write> displacement: array<f32>;
@group(0) @binding(6) var<storage, read_write> fractions: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> candidate: array<f32>;
@group(0) @binding(8) var<storage, read> grad: array<f32>;
@group(0) @binding(9) var<storage, read_write> lastGrad: array<f32>;
@group(0) @binding(10) var<storage, read_write> lastUpdate: array<f32>;

@compute @workgroup_size(64)
fn dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    displacement[o] = proposedPos[o] - originPos[o];
    displacement[o + 1u] = proposedPos[o + 1u] - originPos[o + 1u];
    displacement[o + 2u] = proposedPos[o + 2u] - originPos[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}

// Specialized dat_init for advance_to_predictor: target = inertial - (0, g*dt^2, 0), origin = candidate
@compute @workgroup_size(64)
fn dat_init_predictor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    let gravDisp = u.gravity * u.dt * u.dt;
    displacement[o] = proposedPos[o] - originPos[o];
    displacement[o + 1u] = (proposedPos[o + 1u] - gravDisp) - originPos[o + 1u];
    displacement[o + 2u] = proposedPos[o + 2u] - originPos[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}

// Incremental DAT sphere-budget projection matching leco/_src/solver/dat_kernels.py _apply_incremental
fn projectVertex(i: u32, pt: vec3<f32>) -> vec3<f32> {
    let o = i * 3u;
    let t = bitcast<f32>(atomicLoad(&fractions[i]));
    let disp = vec3<f32>(displacement[o], displacement[o + 1u], displacement[o + 2u]);
    let refP = vec3<f32>(snapshotRef[o], snapshotRef[o + 1u], snapshotRef[o + 2u]);

    let planar = pt + disp * t;
    let dir = planar - pt;
    let offset = pt - refP;
    let r = u.datRadius;
    let a = dot(dir, dir);
    let b = 2.0 * dot(offset, dir);
    let c = dot(offset, offset) - r * r;
    var budget = 1.0;
    if (length(offset + dir) > r && a > 0.0) {
        let disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
        var root = 0.0;
        if (b >= 0.0) {
            root = -2.0 * c / max(b + disc, 1.0e-30);
        } else {
            root = (-b + disc) / max(2.0 * a, 1.0e-30);
        }
        budget = clamp(root, 0.0, 1.0);
    }
    let actualStep = dir * budget;
    let newPos = pt + actualStep;
    candidate[o] = newPos.x;
    candidate[o + 1u] = newPos.y;
    candidate[o + 2u] = newPos.z;

    if (budget < 1.0 || length(newPos - refP) >= r * (1.0 - 1.0e-6)) {
        atomicMax(&scalars.refreshFlag, 1u);
    }
    return actualStep;
}

@compute @workgroup_size(64)
fn dat_apply_incremental(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.vertexCount) { return; }
    let o = gid.x * 3u;
    projectVertex(gid.x, vec3<f32>(originPos[o], originPos[o + 1u], originPos[o + 2u]));
}

// Pair-wise truncation is complete before these dispatches. Each lane can
// now read and replace its own vertex without an intermediate candidate.
fn projectCandidate(i: u32) -> vec3<f32> {
    let o = i * 3u;
    return projectVertex(i, vec3<f32>(candidate[o], candidate[o + 1u], candidate[o + 2u]));
}

@compute @workgroup_size(64)
fn dat_apply_predictor(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u.vertexCount) { projectCandidate(gid.x); }
}

@compute @workgroup_size(64)
fn dat_commit_iteration(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) { return; }
    let step = projectCandidate(i);
    let o = i * 3u;
    for (var axis = 0u; axis < 3u; axis++) {
        lastGrad[o + axis] = grad[o + axis];
        lastUpdate[o + axis] = step[axis];
    }
    if (i == 0u) {
        scalars.logScaleX = scalars.newLogScaleX;
        scalars.logScaleY = scalars.newLogScaleY;
        scalars.logScaleZ = scalars.newLogScaleZ;
    }
}
`,z=`
${M}
${N}
${L}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> originPos: array<f32>;
@group(0) @binding(3) var<storage, read> displacement: array<f32>;
@group(0) @binding(4) var<storage, read> prims: array<u32>; // facesGlobal [F*3] or edgesGlobal [E*2]
@group(0) @binding(5) var<storage, read> pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> fractions: array<atomic<u32>>;

fn readOrig(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(originPos[o], originPos[o + 1u], originPos[o + 2u]);
}

fn readDisp(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(displacement[o], displacement[o + 1u], displacement[o + 2u]);
}

fn atomicMinFrac(vIdx: u32, t: f32) {
    if (t < 1.0) {
        atomicMin(&fractions[vIdx], bitcast<u32>(max(t, 0.0)));
    }
}

@compute @workgroup_size(128)
fn dat_truncate_vt(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    while (pair < count) {
        let v = pairFirst[pair];
        let face = pairSecond[pair];
        let fo = face * 3u;
        let a = prims[fo];
        let b = prims[fo + 1u];
        let c = prims[fo + 2u];

        let pv = readOrig(v);
        let pa = readOrig(a);
        let pb = readOrig(b);
        let pc = readOrig(c);

        let dv = readDisp(v);
        let da = readDisp(a);
        let db = readDisp(b);
        let dc = readDisp(c);

        var coordScale = 1.0;
        coordScale = max(coordScale, maxComp(abs(pv)));
        coordScale = max(coordScale, maxComp(abs(pa)));
        coordScale = max(coordScale, maxComp(abs(pb)));
        coordScale = max(coordScale, maxComp(abs(pc)));
        let sepEps = datSeparationEpsilon(coordScale);

        // Conservative swept-AABB early-out: if strictly separated along any axis by >= 2*sepEps
        // across all t in [0, 1], an axis-aligned plane certifies t = 1 for every vertex.
        let pv1 = pv + dv;
        let pa1 = pa + da;
        let pb1 = pb + db;
        let pc1 = pc + dc;
        let vLo = min(pv, pv1);
        let vHi = max(pv, pv1);
        let tLo = min(min(min(pa, pa1), min(pb, pb1)), min(pc, pc1));
        let tHi = max(max(max(pa, pa1), max(pb, pb1)), max(pc, pc1));
        let pad = vec3<f32>(2.0 * sepEps);
        if (any(vHi + pad < tLo) || any(tHi + pad < vLo)) {
            pair = pair + stride;
            continue;
        }

        let cert = findVTSeparator(pv, pa, pb, pc, sepEps);
        if (cert.valid) {
            let n = cert.n;
            let dvN = max(-dot(n, dv), 0.0);
            let dtN = max(max(dot(n, da), dot(n, db)), max(dot(n, dc), 0.0));
            let plane = placeDatDivisionPlane(n, cert.rigidSupport, cert.gap, dvN, dtN, sepEps);
            atomicMinFrac(v, planarTruncationT(pv, dv, n, plane, u.datGamma, sepEps));
            atomicMinFrac(a, planarTruncationT(pa, da, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(b, planarTruncationT(pb, db, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(c, planarTruncationT(pc, dc, -n, plane, u.datGamma, sepEps));
        }
        pair = pair + stride;
    }
}

@compute @workgroup_size(128)
fn dat_truncate_ee(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    while (pair < count) {
        let e0 = pairFirst[pair];
        let e1 = pairSecond[pair];
        let a = prims[e0 * 2u];
        let b = prims[e0 * 2u + 1u];
        let c = prims[e1 * 2u];
        let d = prims[e1 * 2u + 1u];

        let pa = readOrig(a);
        let pb = readOrig(b);
        let pc = readOrig(c);
        let pd = readOrig(d);

        let da = readDisp(a);
        let db = readDisp(b);
        let dc = readDisp(c);
        let dd = readDisp(d);

        var coordScale = 1.0;
        coordScale = max(coordScale, maxComp(abs(pa)));
        coordScale = max(coordScale, maxComp(abs(pb)));
        coordScale = max(coordScale, maxComp(abs(pc)));
        coordScale = max(coordScale, maxComp(abs(pd)));
        let sepEps = datSeparationEpsilon(coordScale);

        // Conservative swept-AABB early-out
        let pa1 = pa + da;
        let pb1 = pb + db;
        let pc1 = pc + dc;
        let pd1 = pd + dd;
        let e0Lo = min(min(pa, pa1), min(pb, pb1));
        let e0Hi = max(max(pa, pa1), max(pb, pb1));
        let e1Lo = min(min(pc, pc1), min(pd, pd1));
        let e1Hi = max(max(pc, pc1), max(pd, pd1));
        let pad = vec3<f32>(2.0 * sepEps);
        if (any(e0Hi + pad < e1Lo) || any(e1Hi + pad < e0Lo)) {
            pair = pair + stride;
            continue;
        }

        let cert = findEESeparator(pa, pb, pc, pd, sepEps);
        if (cert.valid) {
            let n = cert.n;
            let de0 = max(max(-dot(n, da), -dot(n, db)), 0.0);
            let de1 = max(max(dot(n, dc), dot(n, dd)), 0.0);
            let plane = placeDatDivisionPlane(n, cert.rigidSupport, cert.gap, de0, de1, sepEps);
            atomicMinFrac(a, planarTruncationT(pa, da, n, plane, u.datGamma, sepEps));
            atomicMinFrac(b, planarTruncationT(pb, db, n, plane, u.datGamma, sepEps));
            atomicMinFrac(c, planarTruncationT(pc, dc, -n, plane, u.datGamma, sepEps));
            atomicMinFrac(d, planarTruncationT(pd, dd, -n, plane, u.datGamma, sepEps));
        }
        pair = pair + stride;
    }
}
`;function se(e,t){return`${t?`enable f16;
alias NetFloat = f16;`:`alias NetFloat = f32;`}\n${e}`}var B=`
const W_ENC0_W: u32 = ${e.inputEnc0W}u;
const W_ENC0_B: u32 = ${e.inputEnc0B}u;
const W_ENC2_W: u32 = ${e.inputEnc2W}u;
const W_ENC2_B: u32 = ${e.inputEnc2B}u;
const W_NORM1_W: u32 = ${e.norm1W}u;
const W_NORM1_B: u32 = ${e.norm1B}u;
const W_PROJ_W: u32 = ${e.projW}u;
const W_PROJ_B: u32 = ${e.projB}u;
const W_NORM2_W: u32 = ${e.norm2W}u;
const W_NORM2_B: u32 = ${e.norm2B}u;
const W_MLP0_W: u32 = ${e.mlp0W}u;
const W_MLP0_B: u32 = ${e.mlp0B}u;
const W_MLP2_W: u32 = ${e.mlp2W}u;
const W_MLP2_B: u32 = ${e.mlp2B}u;
const W_OUTN_W: u32 = ${e.outNormW}u;
const W_OUTN_B: u32 = ${e.outNormB}u;
const W_DIR0_W: u32 = ${e.dir0W}u;
const W_DIR0_B: u32 = ${e.dir0B}u;
const W_DIR2_W: u32 = ${e.dir2W}u;
const W_DIR2_B: u32 = ${e.dir2B}u;
const W_SCL0_W: u32 = ${e.scale0W}u;
const W_SCL0_B: u32 = ${e.scale0B}u;
const W_SCL2_W: u32 = ${e.scale2W}u;
const W_SCL2_B: u32 = ${e.scale2B}u;

const FLT_TINY: f32 = 1.17549435e-38;
const INV_SQRT2: f32 = 0.7071067811865475;

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

`,V=`
${M}

const FLT_TINY: f32 = 1.17549435e-38;

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> partial: array<vec2<f32>>;
var<workgroup> scratch: array<f32, 64>;

@compute @workgroup_size(64)
fn rms_finalize(@builtin(local_invocation_index) lane: u32) {
    let groups = (u.vertexCount + 63u) / 64u;
    var localPeak = 0.0;
    for (var g = lane; g < groups; g += 64u) { localPeak = max(localPeak, partial[g].x); }
    scratch[lane] = localPeak;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { scratch[lane] = max(scratch[lane], scratch[lane + k]); }
        workgroupBarrier();
    }
    let peak = workgroupUniformLoad(&scratch[0]);
    var sum = 0.0;
    for (var g = lane; g < groups; g += 64u) {
        let p = partial[g];
        let ratio = p.x / max(peak, FLT_TINY);
        sum += p.y * ratio * ratio;
    }
    scratch[lane] = sum;
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { scratch[lane] += scratch[lane + k]; }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let meanSq = scratch[0] / (3.0 * f32(u.vertexCount));
        scalars.gradRms = max(peak * sqrt(max(meanSq, FLT_TINY)), FLT_TINY);
        scalars.gradNormSq = peak * peak * meanSq;
    }
}
`,H=`
fn weight(i: u32) -> f32 {
    return f32(weights[i / 2u][i % 2u]);
}

fn densePair(matrix: u32, inputs: u32, block: u32, k: u32, lane: u32) -> vec2<f32> {
    return vec2<f32>(weights[matrix / 2u + (block * inputs + k) * 16u + lane]);
}
`,ce=`
// A register vector holds the same channel from four consecutive vertices.
// Sixteen lanes share their activations and reuse every weight across all four.
const VERTICES_PER_TILE = 16u;
var<workgroup> activations: array<vec4<NetFloat>, 384>; // 4 rows x 96 channels
var<workgroup> partial: array<vec4<f32>, 64>; // 4 rows x 16 lanes

fn projectPair(row: u32, lane: u32, matrix: u32, bias: u32, block: u32) -> array<vec4<NetFloat>, 2> {
    let channel = block * 32u + lane;
    var lo = vec4<f32>(weight(bias + channel));
    var hi = vec4<f32>(weight(bias + channel + 16u));
    for (var k = 0u; k < 96u; k++) {
        let x = vec4<f32>(activations[row * 96u + k]);
        let w = densePair(matrix, 96u, block, k, lane);
        lo = fma(x, vec4<f32>(w.x), lo);
        hi = fma(x, vec4<f32>(w.y), hi);
    }
    return array<vec4<NetFloat>, 2>(vec4<NetFloat>(lo), vec4<NetFloat>(hi));
}

// Keep the same 16-lane summation tree for all four vertices.
fn channelMean(sum: vec4<f32>, row: u32, lane: u32) -> vec4<f32> {
    let base = row * 16u;
    partial[base + lane] = sum;
    workgroupBarrier();
    for (var stride = 8u; stride >= 2u; stride /= 2u) {
        if (lane < stride) {
            partial[base + lane] += partial[base + lane + stride];
        }
        workgroupBarrier();
    }
    let mean = (partial[base] + partial[base + 1u]) / 96.0;
    workgroupBarrier();
    return mean;
}

fn normalize(hidden: array<vec4<NetFloat>, 6>, row: u32, lane: u32, scale: u32, bias: u32, valid: vec4<bool>) {
    var h: array<vec4<f32>, 6>;
    for (var r = 0u; r < 6u; r++) {
        h[r] = vec4<f32>(hidden[r]);
    }
    let mean = channelMean(h[0] + h[1] + h[2] + h[3] + h[4] + h[5], row, lane);
    var variance = vec4<f32>(0.0);
    for (var r = 0u; r < 6u; r++) {
        let d = h[r] - mean;
        variance = fma(d, d, variance);
    }
    let invStd = inverseSqrt(channelMean(variance, row, lane) + 1.0e-5);
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        let result = (h[r] - mean) * invStd * weight(scale + channel) + weight(bias + channel);
        activations[row * 96u + channel] = vec4<NetFloat>(select(vec4<f32>(0.0), result, valid));
    }
    workgroupBarrier();
}

`,le=`
${M}
${B}

// 7 storage buffers (<= 8 WebGPU limit)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> weights: array<vec2<NetFloat>>;
${H}
@group(0) @binding(3) var<storage, read> grad: array<f32>;
@group(0) @binding(4) var<storage, read> lastGrad: array<f32>;
@group(0) @binding(5) var<storage, read> lastUpdate: array<f32>;
@group(0) @binding(6) var<storage, read_write> hiddenOut: array<NetFloat>; // [N * 96]
@group(0) @binding(7) var<storage, read_write> norm1Out: array<NetFloat>;  // [N * 96]

${ce}
var<workgroup> features: array<vec4<NetFloat>, 36>; // 4 rows x 9 features

@compute @workgroup_size(16, 4)
fn nn_encode_norm1(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let row = lid.y;
    let vertex = group.x * VERTICES_PER_TILE + row * 4u;
    let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(u.vertexCount);
    if (lane < 9u) {
        let axis = lane % 3u;
        let scales = vec3<f32>(scalars.logScaleX, scalars.logScaleY, scalars.logScaleZ);
        let divisor = select(max(exp(scales[axis]), FLT_TINY), scalars.gradRms, lane < 6u);
        var feature = vec4<f32>(0.0);
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 3u + axis;
                if (lane < 3u) { feature[v] = grad[i]; }
                else if (lane < 6u) { feature[v] = lastGrad[i]; }
                else { feature[v] = lastUpdate[i]; }
            }
        }
        // Beyond ±10 tanh rounds to ±1 in FP32. Bound the argument before
        // the device implementation evaluates it during sharp contact impulses.
        let normalized = clamp((feature / divisor) * 0.1,vec4<f32>(-10.0),vec4<f32>(10.0));
        features[row * 9u + lane] = vec4<NetFloat>(10.0 * tanh(normalized));
    }
    workgroupBarrier();

    for (var r = 0u; r < 6u; r++) {
        let oc = r * 16u + lane;
        var sum = vec4<f32>(weight(W_ENC0_B + oc));
        for (var k = 0u; k < 9u; k++) {
            sum = fma(vec4<f32>(features[row * 9u + k]), vec4<f32>(weight(W_ENC0_W + oc * 9u + k)), sum);
        }
        let x = vec4<f32>(vec4<NetFloat>(sum));
        activations[row * 96u + oc] = vec4<NetFloat>(x / (1.0 + exp(-x)));
    }
    workgroupBarrier();

    var h: array<vec4<NetFloat>, 6>;
    var hf: array<vec4<f32>, 6>;
    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_ENC2_W, W_ENC2_B, block);
        h[2u * block] = p[0];
        h[2u * block + 1u] = p[1];
        hf[2u * block] = vec4<f32>(p[0]);
        hf[2u * block + 1u] = vec4<f32>(p[1]);
    }
    let mean = channelMean(hf[0] + hf[1] + hf[2] + hf[3] + hf[4] + hf[5], row, lane);
    var variance = vec4<f32>(0.0);
    for (var r = 0u; r < 6u; r++) {
        let d = hf[r] - mean;
        variance = fma(d, d, variance);
    }
    let invStd = inverseSqrt(channelMean(variance, row, lane) + 1.0e-5);
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        let normalized = vec4<NetFloat>((hf[r] - mean) * invStd * weight(W_NORM1_W + channel) + weight(W_NORM1_B + channel));
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 96u + channel;
                hiddenOut[i] = h[r][v];
                norm1Out[i] = normalized[v];
            }
        }
    }
}
`,ue=`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> norm1In: array<NetFloat>;   // [N * 96]
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>; // [N + 1]
@group(0) @binding(3) var<storage, read> graphSrc: array<u32>;    // [E_dir]
@group(0) @binding(4) var<storage, read_write> meanOut: array<NetFloat>; // [N * 96]

// Compensate reciprocal rounding before storing the mean at network precision,
// as in leco/_src/nn/kernels.py.
fn neighborMean(total: f32, degree: f32, reciprocal: f32) -> NetFloat {
    let quotient = total * reciprocal;
    return NetFloat(fma(fma(-quotient, degree, total), reciprocal, quotient));
}

// 32 lanes across channels (3 channels/lane = 96), 4 vertices per workgroup -> 100% coalesced 128B loads!
@compute @workgroup_size(32, 4)
fn nn_csr_mean(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v = wgid.x * 4u + lid.y;
    if (v >= u.vertexCount) {
        return;
    }
    let tx = lid.x; // 0..31
    let begin = graphRowPtr[v];
    let end = graphRowPtr[v + 1u];

    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    for (var e = begin; e < end; e = e + 1u) {
        let base = graphSrc[e] * 96u + tx;
        s0 += f32(norm1In[base]);
        s1 += f32(norm1In[base + 32u]);
        s2 += f32(norm1In[base + 64u]);
    }
    let deg = f32(max(end - begin, 1u));
    let invDeg = 1.0 / deg;
    let outBase = v * 96u + tx;
    meanOut[outBase] = neighborMean(s0, deg, invDeg);
    meanOut[outBase + 32u] = neighborMean(s1, deg, invDeg);
    meanOut[outBase + 64u] = neighborMean(s2, deg, invDeg);
}
`,U=`
${M}
${B}

// 6 storage buffers (<= 8 WebGPU limit)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> weights: array<vec2<NetFloat>>;
${H}
@group(0) @binding(2) var<storage, read> hiddenIn: array<NetFloat>;  // [N * 96]
@group(0) @binding(3) var<storage, read> meanIn: array<NetFloat>;    // [N * 96]
@group(0) @binding(4) var<storage, read_write> dirOut: array<f32>;      // [N * 3]
@group(0) @binding(5) var<storage, read_write> poolPartial: array<f32>; // [numPoolGroups * 96]

${ce}
var<workgroup> hiddenTile: array<vec4<NetFloat>, 384>; // 4 rows x 96 channels

fn gelu4(input: vec4<NetFloat>) -> vec4<NetFloat> {
    let x = vec4<f32>(input);
    let z = x * INV_SQRT2;
    let a = abs(z);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    let erf = select(1.0 - poly * exp(-a * a), vec4<f32>(1.0), a >= vec4<f32>(6.0));
    return vec4<NetFloat>(0.5 * x * (1.0 + select(-erf, erf, z >= vec4<f32>(0.0))));
}

@compute @workgroup_size(16, 4)
fn nn_block_and_heads(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let row = lid.y;
    let vertex = group.x * VERTICES_PER_TILE + row * 4u;
    let valid = vertex + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(u.vertexCount);
    var h: array<vec4<NetFloat>, 6>;
    for (var r = 0u; r < 6u; r++) {
        let channel = r * 16u + lane;
        var input = vec4<NetFloat>(0.0);
        var residual = vec4<NetFloat>(0.0);
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                let i = (vertex + v) * 96u + channel;
                input[v] = meanIn[i];
                residual[v] = hiddenIn[i];
            }
        }
        activations[row * 96u + channel] = input;
        h[r] = residual;
    }
    workgroupBarrier();

    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_PROJ_W, W_PROJ_B, block);
        h[block * 2u] += p[0];
        h[block * 2u + 1u] += p[1];
    }
    normalize(h, row, lane, W_NORM2_W, W_NORM2_B, valid);

    // Stream the 384-wide MLP through 96 hidden channels at a time.
    var mlp: array<vec4<f32>, 6>;
    for (var r = 0u; r < 6u; r++) {
        mlp[r] = vec4<f32>(weight(W_MLP2_B + r * 16u + lane));
    }
    for (var tile = 0u; tile < 4u; tile++) {
        for (var part = 0u; part < 3u; part++) {
            let block = tile * 3u + part;
            let p = projectPair(row, lane, W_MLP0_W, W_MLP0_B, block);
            hiddenTile[row * 96u + part * 32u + lane] = gelu4(p[0]);
            hiddenTile[row * 96u + part * 32u + lane + 16u] = gelu4(p[1]);
        }
        workgroupBarrier();
        for (var b = 0u; b < 3u; b++) {
            var lo = mlp[b * 2u];
            var hi = mlp[b * 2u + 1u];
            for (var k = 0u; k < 96u; k++) {
                let x = vec4<f32>(hiddenTile[row * 96u + k]);
                let w = densePair(W_MLP2_W, 384u, b, tile * 96u + k, lane);
                lo = fma(x, vec4<f32>(w.x), lo);
                hi = fma(x, vec4<f32>(w.y), hi);
            }
            mlp[b * 2u] = lo;
            mlp[b * 2u + 1u] = hi;
        }
        workgroupBarrier();
    }
    for (var r = 0u; r < 6u; r++) {
        h[r] += vec4<NetFloat>(mlp[r]);
    }
    normalize(h, row, lane, W_OUTN_W, W_OUTN_B, valid);

    if (row == 0u) {
        for (var r = 0u; r < 6u; r++) {
            let channel = r * 16u + lane;
            var sum = 0.0;
            for (var i = 0u; i < 4u; i++) {
                let x = vec4<f32>(activations[i * 96u + channel]);
                sum = sum + x.x + x.y + x.z + x.w;
            }
            poolPartial[group.x * 96u + channel] = sum;
        }
    }

    for (var block = 0u; block < 3u; block++) {
        let p = projectPair(row, lane, W_DIR0_W, W_DIR0_B, block);
        for (var i = 0u; i < 2u; i++) {
            let x = vec4<f32>(p[i]);
            h[block * 2u + i] = vec4<NetFloat>(x / (1.0 + exp(-x)));
        }
    }
    workgroupBarrier();
    for (var r = 0u; r < 6u; r++) {
        activations[row * 96u + r * 16u + lane] = h[r];
    }
    workgroupBarrier();
    if (lane < 3u) {
        var s = vec4<f32>(weight(W_DIR2_B + lane));
        for (var k = 0u; k < 96u; k++) {
            s = fma(vec4<f32>(activations[row * 96u + k]), vec4<f32>(weight(W_DIR2_W + lane * 96u + k)), s);
        }
        let logits = vec4<f32>(vec4<NetFloat>(s));
        let dir = vec4<NetFloat>(tanh(logits));
        for (var v = 0u; v < 4u; v++) {
            if (valid[v]) {
                dirOut[(vertex + v) * 3u + lane] = f32(dir[v]);
            }
        }
    }
}
`,de=`
${M}
${B}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> weights: array<NetFloat>;
@group(0) @binding(3) var<storage, read> poolPartial: array<f32>;

var<workgroup> shPool: array<f32, 96>;
var<workgroup> shH1: array<f32, 96>;

@compute @workgroup_size(96)
fn nn_scale_head(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x; // 0..95
    var sum = 0.0;
    for (var g: u32 = 0u; g < u.numPoolGroups; g = g + 1u) {
        sum += poolPartial[g * 96u + c];
    }
    shPool[c] = f32(NetFloat(sum / f32(u.vertexCount)));
    workgroupBarrier();

    var h = f32(weights[W_SCL0_B + c]);
    let wBase = W_SCL0_W + c * 96u;
    for (var k: u32 = 0u; k < 96u; k = k + 1u) {
        h = fma(shPool[k], f32(weights[wBase + k]), h);
    }
    shH1[c] = f32(NetFloat(silu(f32(NetFloat(h)))));
    workgroupBarrier();

    if (c < 3u) {
        var raw = f32(weights[W_SCL2_B + c]);
        let w2 = W_SCL2_W + c * 96u;
        for (var k: u32 = 0u; k < 96u; k = k + 1u) {
            raw = fma(shH1[k], f32(weights[w2 + k]), raw);
        }
        let halfLogit = NetFloat(raw) * NetFloat(0.5);
        let ctrl = f32(NetFloat(2.0) * NetFloat(tanh(f32(halfLogit))) - NetFloat(1.0));
        if (c == 0u) {
            scalars.newLogScaleX = scalars.logScaleX + ctrl;
        } else if (c == 1u) {
            scalars.newLogScaleY = scalars.logScaleY + ctrl;
        } else {
            scalars.newLogScaleZ = scalars.logScaleZ + ctrl;
        }
    }
}
`,fe=`
${M}

// Combines update proposal + DAT initialization (zeroes refreshFlag, sets fractions=1, displacement = exp(newLogScale)*dir)
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> dirIn: array<f32>;
@group(0) @binding(3) var<storage, read_write> displacement: array<f32>;
@group(0) @binding(4) var<storage, read_write> fractions: array<atomic<u32>>;

@compute @workgroup_size(64)
fn nn_propose_dat_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.refreshFlag, 0u);
    }
    if (i >= u.vertexCount) {
        return;
    }
    let sx = exp(scalars.newLogScaleX);
    let sy = exp(scalars.newLogScaleY);
    let sz = exp(scalars.newLogScaleZ);
    let o = i * 3u;
    displacement[o] = sx * dirIn[o];
    displacement[o + 1u] = sy * dirIn[o + 1u];
    displacement[o + 2u] = sz * dirIn[o + 2u];
    atomicStore(&fractions[i], bitcast<u32>(1.0f));
}
`,pe=e=>`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read_write> pos: array<f32>;
@group(0) @binding(3) var<storage, read_write> vel: array<f32>;
@group(0) @binding(4) var<storage, read_write> inertial: array<f32>;
@group(0) @binding(5) var<storage, read_write> candidate: array<f32>;
@group(0) @binding(6) var<storage, read_write> bodyContact: array<f32>; // [N * 6]: point.xyz, normal.xyz
@group(0) @binding(7) var<storage, read_write> rawVel: array<f32>; // scratch copy for race-free neighbor velocity damping

fn readPos(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

fn readVel(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(vel[o], vel[o + 1u], vel[o + 2u]);
}

fn readCand(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(candidate[o], candidate[o + 1u], candidate[o + 2u]);
}

// Exact signed closest point & outward normal on an axis-aligned box.
fn queryBox(p: vec3<f32>, c: vec3<f32>, b: vec3<f32>) -> array<vec3<f32>, 2> {
    let lp = p - c;
    let q = clamp(lp, -b, b);
    let diff = lp - q;
    let d2 = dot(diff, diff);
    if (d2 > 1.0e-18) {
        return array<vec3<f32>, 2>(c + q, diff * inverseSqrt(d2));
    }
    let dxPos = b.x - lp.x;
    let dxNeg = lp.x + b.x;
    let dyPos = b.y - lp.y;
    let dyNeg = lp.y + b.y;
    let dzPos = b.z - lp.z;
    let dzNeg = lp.z + b.z;

    var best = dyPos;
    var closest = vec3<f32>(p.x, c.y + b.y, p.z);
    var normal = vec3<f32>(0.0, 1.0, 0.0);

    if (dyNeg < best) { best = dyNeg; closest = vec3<f32>(p.x, c.y - b.y, p.z); normal = vec3<f32>(0.0, -1.0, 0.0); }
    if (dxPos < best) { best = dxPos; closest = vec3<f32>(c.x + b.x, p.y, p.z); normal = vec3<f32>(1.0, 0.0, 0.0); }
    if (dxNeg < best) { best = dxNeg; closest = vec3<f32>(c.x - b.x, p.y, p.z); normal = vec3<f32>(-1.0, 0.0, 0.0); }
    if (dzPos < best) { best = dzPos; closest = vec3<f32>(p.x, p.y, c.z + b.z); normal = vec3<f32>(0.0, 0.0, 1.0); }
    if (dzNeg < best) { closest = vec3<f32>(p.x, p.y, c.z - b.z); normal = vec3<f32>(0.0, 0.0, -1.0); }
    return array<vec3<f32>, 2>(closest, normal);
}

fn queryGroundBox(p: vec3<f32>) -> array<vec3<f32>, 2> {
    return queryBox(
        p,
        vec3<f32>(0.0, -u.groundHalfY, 0.0),
        vec3<f32>(u.groundHalfX, u.groundHalfY, u.groundHalfZ),
    );
}

${e===`cloth`?`
// Exact analytic closest point on sphere (center = (0, R, 0)) vs ground box.
fn closestBody(p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ground = queryGroundBox(p);
    let groundSd = dot(p - ground[0], ground[1]);
    let center = vec3<f32>(0.0, u.sphereRadius, 0.0);
    let d = p - center;
    let d2 = dot(d, d);
    let dist = sqrt(d2);
    let sphereSd = dist - u.sphereRadius;
    if (sphereSd < groundSd) {
        let n = select(vec3<f32>(0.0, 1.0, 0.0), d / dist, d2 > 1.0e-18);
        return array<vec3<f32>, 2>(center + n * u.sphereRadius, n);
    }
    return ground;
}
`:e===`manipulation`?`
// Exact analytic tabletop box centered at (0, ${_}, 0) vs ground box.
fn closestBody(p: vec3<f32>) -> array<vec3<f32>, 2> {
    let ground = queryGroundBox(p);
    let table = queryBox(
        p,
        vec3<f32>(0.0, ${_}, 0.0),
        vec3<f32>(${g}, ${_}, ${v}),
    );
    let gSd = dot(p - ground[0], ground[1]);
    let tSd = dot(p - table[0], table[1]);
    if (tSd < gSd) {
        return table;
    }
    return ground;
}
`:``}

@compute @workgroup_size(64)
fn prepare_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        atomicStore(&scalars.invertedTets, 0u);
        atomicStore(&scalars.lowestYU32, floatToOrderedU32(1.0e9));
        atomicStore(&scalars.maxSpeedSqU32, 0u);
        atomicStore(&scalars.vtOverflow, 0u);
        atomicStore(&scalars.eeOverflow, 0u);
        atomicStore(&scalars.contribOverflow, 0u);
        atomicStore(&scalars.detectCount, 0u);
        atomicStore(&scalars.refreshFlag, 1u); // Trigger initial detect(positions)
        scalars.predictorActive = 1u;
    }
    if (i >= u.vertexCount) {
        return;
    }
    let x = readPos(i);
    let v = readVel(i);
    let bo = i * 6u;
    let bc = ${e===`ball`?`queryGroundBox(x)`:`closestBody(x)`};
    bodyContact[bo] = bc[0].x;
    bodyContact[bo + 1u] = bc[0].y;
    bodyContact[bo + 2u] = bc[0].z;
    bodyContact[bo + 3u] = bc[1].x;
    bodyContact[bo + 4u] = bc[1].y;
    bodyContact[bo + 5u] = bc[1].z;

    let inert = x + u.dt * v;
    let o = i * 3u;
    inertial[o] = inert.x;
    inertial[o + 1u] = inert.y;
    inertial[o + 2u] = inert.z;
}

@compute @workgroup_size(64)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    let oldX = readPos(i);
    let newX = readCand(i);
    let prevV = readVel(i);
    var newV = (newX - oldX) / u.dt;

    // Mild high-frequency reversal damping (> 90 deg velocity flip in a single 3.3 ms step)
    if (u.relDamping > 0.0) {
        let newSq = dot(newV, newV);
        let prevSq = dot(prevV, prevV);
        if (newSq > 1.0e-12 && prevSq > 1.0e-12) {
            let cosAngle = dot(newV, prevV) * inverseSqrt(newSq * prevSq);
            let rev = max(0.0, -cosAngle);
            newV *= 1.0 - min(0.45, u.relDamping * 2.5) * rev;
        }
    }

    let o = i * 3u;
    vel[o] = newV.x;
    vel[o + 1u] = newV.y;
    vel[o + 2u] = newV.z;
    if (u.relDamping > 0.0 || u.sleepSpeed > 0.0) {
        rawVel[o] = newV.x;
        rawVel[o + 1u] = newV.y;
        rawVel[o + 2u] = newV.z;
    }
    pos[o] = newX.x;
    pos[o + 1u] = newX.y;
    pos[o + 2u] = newX.z;
}
`,me=`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> rawVel: array<f32>;
@group(0) @binding(2) var<storage, read> graphRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> graphSrc: array<u32>;
@group(0) @binding(4) var<storage, read_write> vel: array<f32>;

@compute @workgroup_size(64)
fn damp_velocity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    let o = i * 3u;
    var v = vec3<f32>(rawVel[o], rawVel[o + 1u], rawVel[o + 2u]);

    // 1. 1-ring relative velocity damping (preserves freefall & rigid translation,
    //    suppresses high-frequency elastic tentacle and cloth oscillation).
    if (u.relDamping > 0.0) {
        let begin = graphRowPtr[i];
        let end = graphRowPtr[i + 1u];
        var avg = vec3<f32>(0.0);
        for (var e = begin; e < end; e = e + 1u) {
            let nb = graphSrc[e] * 3u;
            avg += vec3<f32>(rawVel[nb], rawVel[nb + 1u], rawVel[nb + 2u]);
        }
        avg /= f32(max(end - begin, 1u));
        v = mix(v, avg, u.relDamping);
    }

    // 2. Quadratic-onset micro-settling damping:
    //    Zero slope at v = sleepSpeed (~5-7 cm/s) so visible bouncing decays smoothly
    //    without a sudden freeze, while strongly suppressing sub-2.5 cm/s resting jitter.
    if (u.sleepSpeed > 0.0) {
        let speed = length(v);
        let remain = 1.0 - smoothstep(0.0, u.sleepSpeed, speed);
        let w = remain * remain;
        v *= mix(1.0, u.sleepFactor, w);
    }

    vel[o] = v.x;
    vel[o + 1u] = v.y;
    vel[o + 2u] = v.z;
}
`,W=`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> tets: array<u32>;
@group(0) @binding(3) var<storage, read> dmInv: array<f32>;
@group(0) @binding(4) var<storage, read> tetVol: array<f32>;
@group(0) @binding(5) var<storage, read_write> cornerGrad: array<f32>; // [T * 12]
@group(0) @binding(6) var<storage, read_write> scalars: SimScalars;

fn readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}

// Stable Neo-Hookean elasticity matching leco/_src/solver/tet_elasticity.py
@compute @workgroup_size(64)
fn tet_elasticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t == 0u) {
        atomicStore(&scalars.contribCount, 0u);
    }
    if (t >= u.tetCount) {
        return;
    }
    let to = t * 4u;
    let i = tets[to];
    let j = tets[to + 1u];
    let k = tets[to + 2u];
    let l = tets[to + 3u];

    let xi = readV3(i);
    let ds = mat3x3<f32>(readV3(j) - xi, readV3(k) - xi, readV3(l) - xi);

    let mo = t * 9u;
    let dm = mat3x3<f32>(
        vec3<f32>(dmInv[mo], dmInv[mo + 1u], dmInv[mo + 2u]),
        vec3<f32>(dmInv[mo + 3u], dmInv[mo + 4u], dmInv[mo + 5u]),
        vec3<f32>(dmInv[mo + 6u], dmInv[mo + 7u], dmInv[mo + 8u]),
    );

    let f = ds * dm;
    let f0 = f[0];
    let f1 = f[1];
    let f2 = f[2];

    let c0 = cross(f1, f2);
    let c1 = cross(f2, f0);
    let c2 = cross(f0, f1);

    let detF = dot(f0, c0);
    let stretch = detF - u.alpha;
    let pressure = u.lam * stretch;

    let stress = mat3x3<f32>(
        u.mu * f0 + pressure * c0,
        u.mu * f1 + pressure * c1,
        u.mu * f2 + pressure * c2,
    );

    let vol = tetVol[t];
    let h = vol * (stress * transpose(dm));
    let gj = h[0];
    let gk = h[1];
    let gl = h[2];
    let gi = -gj - gk - gl;

    let co = t * 12u;
    cornerGrad[co] = gi.x;
    cornerGrad[co + 1u] = gi.y;
    cornerGrad[co + 2u] = gi.z;
    cornerGrad[co + 3u] = gj.x;
    cornerGrad[co + 4u] = gj.y;
    cornerGrad[co + 5u] = gj.z;
    cornerGrad[co + 6u] = gk.x;
    cornerGrad[co + 7u] = gk.y;
    cornerGrad[co + 8u] = gk.z;
    cornerGrad[co + 9u] = gl.x;
    cornerGrad[co + 10u] = gl.y;
    cornerGrad[co + 11u] = gl.z;
}
`,G=e=>`
${M}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(3) var<storage, read> velocity: array<f32>;
${e?`
@group(0) @binding(4) var<storage, read> tets: array<u32>;
@group(0) @binding(5) var<storage, read> dmInv: array<f32>;

fn readV3(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}
`:``}

@compute @workgroup_size(64)
fn measure_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u.vertexCount) {
        let o = gid.x * 3u;
        let v = vec3<f32>(velocity[o], velocity[o + 1u], velocity[o + 2u]);
        atomicMin(&scalars.lowestYU32, floatToOrderedU32(x[o + 1u]));
        atomicMax(&scalars.maxSpeedSqU32, bitcast<u32>(dot(v, v)));
    }
${e?`
    let t = gid.x;
    if (t >= u.tetCount) {
        return;
    }
    let to = t * 4u;
    let xi = readV3(tets[to]);
    let ds = mat3x3<f32>(readV3(tets[to + 1u]) - xi, readV3(tets[to + 2u]) - xi, readV3(tets[to + 3u]) - xi);
    let mo = t * 9u;
    let dm = mat3x3<f32>(
        vec3<f32>(dmInv[mo], dmInv[mo + 1u], dmInv[mo + 2u]),
        vec3<f32>(dmInv[mo + 3u], dmInv[mo + 4u], dmInv[mo + 5u]),
        vec3<f32>(dmInv[mo + 6u], dmInv[mo + 7u], dmInv[mo + 8u]),
    );
    let f = ds * dm;
    let detF = dot(f[0], cross(f[1], f[2]));
    if (detF <= 0.0) {
        atomicAdd(&scalars.invertedTets, 1u);
    }
`:``}
}
`,K=`
struct ContactContribution {
    gradient: vec3<f32>,
    next: u32, // one-based record index, zero ends the list
};
`,he=`
${M}
${N}
${K}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> scalars: SimScalars;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> currentPos: array<f32>;
@group(0) @binding(4) var<storage, read> prims: array<u32>; // facesGlobal [F*3] for VT, edgesGlobal [E*2] for EE
@group(0) @binding(5) var<storage, read> pairFirst: array<u32>;
@group(0) @binding(6) var<storage, read> pairSecond: array<u32>;
@group(0) @binding(7) var<storage, read_write> contactHeads: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> contributions: array<ContactContribution>;

fn readX(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
}

fn readCur(idx: u32) -> vec3<f32> {
    let o = idx * 3u;
    return vec3<f32>(currentPos[o], currentPos[o + 1u], currentPos[o + 2u]);
}

// Allocate contribution records dynamically only for active contacts (dist < clothRadius).
fn recordContact(vertex: u32, gradient: vec3<f32>) {
    let valid = select(vec3<f32>(0.0), gradient, abs(gradient) < vec3<f32>(1.0e20));
    if (any(valid != vec3<f32>(0.0))) {
        let slot = atomicAdd(&scalars.contribCount, 1u);
        if (slot < u.maxContribs) {
            let next = atomicExchange(&contactHeads[vertex], slot + 1u);
            contributions[slot] = ContactContribution(valid, next);
        } else {
            atomicStore(&scalars.contribOverflow, 1u);
        }
    }
}

// Vertex-Triangle self-contact + friction matching leco/_src/solver/kernels.py cloth_energy (VT branch)
@compute @workgroup_size(128)
fn self_contact_vt(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.vtCount), u.maxVtPairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    let radius = u.clothRadius;
    while (pair < count) {
        let v0 = pairFirst[pair];
        let face = pairSecond[pair];
        let fo = face * 3u;
        let v1 = prims[fo];
        let v2 = prims[fo + 1u];
        let v3 = prims[fo + 2u];

        let pt = readX(v0);
        let a = readX(v1);
        let b = readX(v2);
        let c = readX(v3);

        let lower = min(a, min(b, c));
        let upper = max(a, max(b, c));
        let mag = max(1.0, max(maxComp(abs(pt)), max(maxComp(abs(lower)), maxComp(abs(upper)))));
        let cutoff = radius + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lower - pt, pt - upper), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let ab = b - a;
            let ac = c - a;
            let axis = cross(ab, ac);
            let axisSq = dot(axis, axis);
            let edgeSq = max(dot(ab, ab), max(dot(ac, ac), dot(c - b, c - b)));
            let ptAxis = dot(pt - a, axis);
            let bAxis = dot(ab, axis);
            let cAxis = dot(ac, axis);
            let loAxis = min(0.0, min(bAxis, cAxis));
            let hiAxis = max(0.0, max(bAxis, cAxis));
            let sepAxis = max(0.0, max(loAxis - ptAxis, ptAxis - hiAxis));
            if (!(axisSq > 1.0e-6 * edgeSq * edgeSq && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
                let tc = triangleClosestPoint(a, b, c, pt);
                let separation = pt - tc.closest;
                let dist = length(separation);
                if (dist < radius && dist > 0.0) {
                    let load = contactLoadCubic(dist, radius, u.clothStiffness);
                    let normal = separation / dist;
                    let w = vec4<f32>(1.0, -tc.bary.x, -tc.bary.y, -tc.bary.z);
                    let rel = w.x * (pt - readCur(v0))
                            + w.y * (a - readCur(v1))
                            + w.z * (b - readCur(v2))
                            + w.w * (c - readCur(v3));
                    let slipGrad = frictionGradient(rel, normal, u.friction * load, u.frictionEps);
                    let fBase = -load * normal + slipGrad;
                    recordContact(v0, w.x * fBase);
                    recordContact(v1, w.y * fBase);
                    recordContact(v2, w.z * fBase);
                    recordContact(v3, w.w * fBase);
                }
            }
        }
        pair = pair + stride;
    }
}

// Edge-Edge self-contact + friction matching leco/_src/solver/kernels.py cloth_energy (EE branch)
// Note: directed EE pairs scatter only onto source edge endpoints (v0, v1).
@compute @workgroup_size(128)
fn self_contact_ee(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let count = min(atomicLoad(&scalars.eeCount), u.maxEePairs);
    let stride = nwg.x * 128u;
    var pair = gid.x;
    let radius = u.clothRadius;
    while (pair < count) {
        let e0 = pairFirst[pair];
        let e1 = pairSecond[pair];
        let v0 = prims[e0 * 2u];
        let v1 = prims[e0 * 2u + 1u];
        let v2 = prims[e1 * 2u];
        let v3 = prims[e1 * 2u + 1u];

        let a = readX(v0);
        let b = readX(v1);
        let c = readX(v2);
        let d = readX(v3);

        let lo1 = min(a, b);
        let hi1 = max(a, b);
        let lo2 = min(c, d);
        let hi2 = max(c, d);
        let mag = max(1.0, max(max(maxComp(abs(lo1)), maxComp(abs(hi1))), max(maxComp(abs(lo2)), maxComp(abs(hi2)))));
        let cutoff = radius + 40.0 * max(1.0e-6, 4.76837158203125e-7 * mag);
        let gap = max(max(lo1 - hi2, lo2 - hi1), vec3<f32>(0.0));
        if (dot(gap, gap) <= cutoff * cutoff) {
            let ab = b - a;
            let cd = d - c;
            let axis = cross(ab, cd);
            let axisSq = dot(axis, axis);
            let bAxis = dot(ab, axis);
            let cAxis = dot(c - a, axis);
            let dAxis = dot(d - a, axis);
            let sepAxis = max(0.0, max(min(0.0, bAxis) - max(cAxis, dAxis), min(cAxis, dAxis) - max(0.0, bAxis)));
            if (!(axisSq > 1.0e-8 * dot(ab, ab) * dot(cd, cd) && sepAxis * sepAxis > cutoff * cutoff * axisSq)) {
                let ee = closestPointEdgeEdge(a, b, c, d, u.edgeParallelEps);
                let s = ee.x;
                let t = ee.y;
                let distSq = ee.z;
                if (distSq < radius * radius && distSq > 0.0) {
                    let separation = (a + s * ab) - (c + t * cd);
                    let dist = sqrt(distSq);
                    let load = contactLoadCubic(dist, radius, u.clothStiffness);
                    let normal = separation / dist;
                    let w = vec4<f32>(1.0 - s, s, t - 1.0, -t);
                    let rel = w.x * (a - readCur(v0))
                            + w.y * (b - readCur(v1))
                            + w.z * (c - readCur(v2))
                            + w.w * (d - readCur(v3));
                    let slipGrad = frictionGradient(rel, normal, u.friction * load, u.frictionEps);
                    let fBase = -load * normal + slipGrad;
                    // Directed EE record differentiates only its source edge (corner < 2)
                    recordContact(v0, w.x * fBase);
                    recordContact(v1, w.y * fBase);
                }
            }
        }
        pair = pair + stride;
    }
}
`,ge=`
${M}
${K}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> cornerGrad: array<f32>;
@group(0) @binding(2) var<storage, read> vElemRowPtr: array<u32>;
@group(0) @binding(3) var<storage, read> vElemCorner: array<u32>;
@group(0) @binding(4) var<storage, read_write> contactHeads: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read> contributions: array<ContactContribution>;

@compute @workgroup_size(64)
fn gather_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.vertexCount) {
        return;
    }
    var g = vec3<f32>(0.0);
    let begin = vElemRowPtr[i];
    let end = vElemRowPtr[i + 1u];
    for (var idx = begin; idx < end; idx = idx + 1u) {
        let ec = vElemCorner[idx];
        let o = ec * 3u;
        g += vec3<f32>(cornerGrad[o], cornerGrad[o + 1u], cornerGrad[o + 2u]);
    }
    // Both contact dispatches have finished. Detach the list for the next iteration.
    var contactGradient = vec3<f32>(0.0);
    var link = atomicExchange(&contactHeads[i], 0u);
    while (link != 0u) {
        let contribution = contributions[link - 1u];
        contactGradient += contribution.gradient;
        link = contribution.next;
    }
    g += contactGradient;
    let vo = i * 3u;
    grad[vo] = g.x;
    grad[vo + 1u] = g.y;
    grad[vo + 2u] = g.z;
}
`,_e=`
${M}
${N}

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> inertial: array<f32>;
@group(0) @binding(3) var<storage, read> currentPos: array<f32>;
@group(0) @binding(4) var<storage, read> restPos: array<f32>;
@group(0) @binding(5) var<storage, read> mass: array<f32>;
@group(0) @binding(6) var<storage, read> bodyContact: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad: array<f32>;

@group(0) @binding(8) var<storage, read_write> rmsPartial: array<vec2<f32>>;
var<workgroup> rmsScratch: array<f32, 64>;

fn addVertexEnergy(i: u32) -> vec3<f32> {
    let o = i * 3u;
    let xi = vec3<f32>(x[o], x[o + 1u], x[o + 2u]);
    let inrt = vec3<f32>(inertial[o], inertial[o + 1u], inertial[o + 2u]);
    let cur = vec3<f32>(currentPos[o], currentPos[o + 1u], currentPos[o + 2u]);
    let m = mass[i];

    // Inertia + Variational IP mass damping + Gravity (axis = 1)
    var g = (m * u.invDt2) * (xi - inrt);
    if (u.massDamping > 0.0) {
        g += (m * u.massDamping / u.dt) * (xi - cur);
    }
    g.y += u.gravity * m;

    // Coulomb friction acts on motion relative to the closest body surface.
    let bo = i * 6u;
    let bPt = vec3<f32>(bodyContact[bo], bodyContact[bo + 1u], bodyContact[bo + 2u]);
    let bN = vec3<f32>(bodyContact[bo + 3u], bodyContact[bo + 4u], bodyContact[bo + 5u]);
    let gap = dot(xi - bPt, bN);
    let load = contactLoadCubic(gap, u.bodyRadius, u.bodyStiffness);
    if (load > 0.0) {
        g -= load * bN;
        var rel = xi - cur;
        let onSphere = u.sphereRadius > 0.0 && bPt.y > 1e-6;
        if (onSphere && u.sphereTurn != 0.0) {
            // Subtract the displacement of the contacting material point on the sphere.
            let s = sin(u.sphereTurn);
            let c = 1.0 - cos(u.sphereTurn);
            rel -= vec3<f32>(c * bPt.x + s * bPt.z, 0.0, c * bPt.z - s * bPt.x);
        }
        g += frictionGradient(rel, bN, u.bodyFriction * load, u.frictionEps);
    }

    // Optional interactive spring pull force (external_forces): inactive when grabStiffness == 0
    if (u.grabStiffness > 0.0 && u.grabVertex < u.vertexCount) {
        let go = u.grabVertex * 3u;
        let gRest = vec3<f32>(restPos[go], restPos[go + 1u], restPos[go + 2u]);
        let iRest = vec3<f32>(restPos[o], restPos[o + 1u], restPos[o + 2u]);
        let rDiff = iRest - gRest;
        let r2 = dot(rDiff, rDiff);
        let sigma2 = u.grabRadius * u.grabRadius;
        // Vertices of the three independent sheets occupy contiguous, equal-sized ranges.
        let sheetSize = max(1u, u.vertexCount / 3u);
        let sameSheet = u.sphereRadius == 0.0 || i / sheetSize == u.grabVertex / sheetSize;
        if (sameSheet && r2 < 9.0 * sigma2) {
            let w = exp(-0.5 * r2 / sigma2);
            // Keep rest-space offset for volumetric bodies; for thin cloth/garments,
            // pinch directly toward grabTarget so folds can freely rotate 180 deg.
            let targetOffset = select(vec3<f32>(0.0), rDiff, u.tetCount > 0u);
            let pullPt = vec3<f32>(u.grabTargetX, u.grabTargetY, u.grabTargetZ) + targetOffset;
            let pullDiff = pullPt - xi;
            let pullDist = length(pullDiff);
            // Keep spring 100% linear for crisp response; only hard-cap extreme snag stretch
            let maxPullDisp = select(0.22, 0.35, u.tetCount > 0u);
            let capScale = select(1.0, maxPullDisp / pullDist, pullDist > maxPullDisp);
            let extForce = (u.grabStiffness * w * capScale) * pullDiff;
            g -= extForce;
        }
    }

    let total = vec3<f32>(grad[o], grad[o + 1u], grad[o + 2u]) + g;
    grad[o] = total.x;
    grad[o + 1u] = total.y;
    grad[o + 2u] = total.z;
    return total;
}

// Reuse the gradient in registers. Scaling by the local peak before squaring
// keeps the partial norm finite for both small and large forces.
@compute @workgroup_size(64)
fn vertex_energy_add(@builtin(global_invocation_id) gid: vec3<u32>,
                     @builtin(local_invocation_index) lane: u32,
                     @builtin(workgroup_id) group: vec3<u32>) {
    var g = vec3<f32>(0.0);
    if (gid.x < u.vertexCount) { g = addVertexEnergy(gid.x); }
    rmsScratch[lane] = max(abs(g.x), max(abs(g.y), abs(g.z)));
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { rmsScratch[lane] = max(rmsScratch[lane], rmsScratch[lane + k]); }
        workgroupBarrier();
    }
    let peak = workgroupUniformLoad(&rmsScratch[0]);
    let scaled = g / max(peak, 1.17549435e-38);
    rmsScratch[lane] = dot(scaled, scaled);
    workgroupBarrier();
    for (var k = 32u; k > 0u; k /= 2u) {
        if (lane < k) { rmsScratch[lane] += rmsScratch[lane + k]; }
        workgroupBarrier();
    }
    if (lane == 0u) { rmsPartial[group.x] = vec2<f32>(peak, rmsScratch[0]); }
}
`,ve=`
struct NormParams {
    surfFaceCount: u32,
    surfVertexCount: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> p: NormParams;
@group(0) @binding(1) var<storage, read> pos: array<f32>;           // [N * 3]
@group(0) @binding(2) var<storage, read> surfaceIds: array<u32>;    // [N_surf]
@group(0) @binding(3) var<storage, read> facesLocal: array<u32>;    // [F * 3]
@group(0) @binding(4) var<storage, read> vFaceRowPtr: array<u32>;   // [N_surf + 1]
@group(0) @binding(5) var<storage, read> vFaceIds: array<u32>;      // [F * 3]
@group(0) @binding(6) var<storage, read_write> faceNormals: array<f32>; // [F * 3]
@group(0) @binding(7) var<storage, read_write> renderVerts: array<f32>; // [N_surf * 6]: pos.xyz, normal.xyz

fn readP(gIdx: u32) -> vec3<f32> {
    let o = gIdx * 3u;
    return vec3<f32>(pos[o], pos[o + 1u], pos[o + 2u]);
}

@compute @workgroup_size(64)
fn compute_face_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= p.surfFaceCount) {
        return;
    }
    let fo = f * 3u;
    let ga = surfaceIds[facesLocal[fo]];
    let gb = surfaceIds[facesLocal[fo + 1u]];
    let gc = surfaceIds[facesLocal[fo + 2u]];
    let a = readP(ga);
    let b = readP(gb);
    let c = readP(gc);
    let n = cross(b - a, c - a);
    faceNormals[fo] = n.x;
    faceNormals[fo + 1u] = n.y;
    faceNormals[fo + 2u] = n.z;
}

@compute @workgroup_size(64)
fn gather_vertex_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sv = gid.x;
    if (sv >= p.surfVertexCount) {
        return;
    }
    let gv = surfaceIds[sv];
    let pt = readP(gv);
    let begin = vFaceRowPtr[sv];
    let end = vFaceRowPtr[sv + 1u];
    var n = vec3<f32>(0.0);
    for (var k = begin; k < end; k = k + 1u) {
        let f = vFaceIds[k];
        let fo = f * 3u;
        n += vec3<f32>(faceNormals[fo], faceNormals[fo + 1u], faceNormals[fo + 2u]);
    }
    let len = length(n);
    if (len > 1.0e-12) {
        n = n / len;
    } else {
        n = vec3<f32>(0.0, 1.0, 0.0);
    }
    let vo = sv * 6u;
    renderVerts[vo] = pt.x;
    renderVerts[vo + 1u] = pt.y;
    renderVerts[vo + 2u] = pt.z;
    renderVerts[vo + 3u] = n.x;
    renderVerts[vo + 4u] = n.y;
    renderVerts[vo + 5u] = n.z;
}
`,ye=`
const PI: f32 = 3.14159265;
const TWO_PI: f32 = 6.2831853;

struct RenderUniforms {
    viewProj: mat4x4<f32>,
    lightViewProj: mat4x4<f32>,
    cameraPos: vec4<f32>,
    lightDir: vec4<f32>,       // xyz = normalized direction toward key light, w = shadow texel size
    bgColor: vec4<f32>,        // linear RGB
    groundColor: vec4<f32>,    // linear RGB
    gridColor: vec4<f32>,      // linear RGB + alpha
    baseColor: vec4<f32>,      // xyz = ball linear RGB, w = isDark (0 or 1)
    grabTarget: vec4<f32>,     // xyz = target world pos, w = active (0 or 1)
    sceneMeta: vec4<u32>,      // x: 0=ball, 1=cloth, 2=manipulation; y: cloth grid; z: grabVertex
    sceneExtra: vec4<f32>,     // x,y: sphere cos/sin; z: ground half-width; w: table top Y
};

@group(0) @binding(0) var<uniform> r: RenderUniforms;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var<storage, read> livePos: array<f32>;

fn oriented(v: vec3<f32>, instance: u32) -> vec3<f32> {
    if (instance != 1u) { return v; }
    return vec3<f32>(
        r.sceneExtra.x * v.x + r.sceneExtra.y * v.z,
        v.y,
        r.sceneExtra.x * v.z - r.sceneExtra.y * v.x,
    );
}

// --- Shadow Pass ---
@vertex
fn shadow_vs(@location(0) pos: vec3<f32>, @builtin(instance_index) instance: u32) -> @builtin(position) vec4<f32> {
    return r.lightViewProj * vec4<f32>(oriented(pos, instance), 1.0);
}

// Interleaved Gradient Noise for per-pixel Vogel-disk rotation (removes PCF banding)
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// 12-tap rotated Vogel-disk PCF shadow filter
fn sampleShadow(worldPos: vec3<f32>, bias: f32, pixelCoord: vec2<f32>, radiusTexels: f32) -> f32 {
    let lc = r.lightViewProj * vec4<f32>(worldPos, 1.0);
    let ndc = lc.xyz / lc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let inBounds = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0;
    if (!inBounds) {
        return 1.0;
    }
    let texel = r.lightDir.w;
    let depth = clamp(ndc.z - bias, 0.0, 1.0);
    let angleOffset = ign(pixelCoord) * TWO_PI;
    var sum = 0.0;
    const TAPS: i32 = 12;
    const GOLDEN_ANGLE: f32 = 2.39996323;
    for (var i: i32 = 0; i < TAPS; i = i + 1) {
        let fi = f32(i);
        let rad = sqrt((fi + 0.5) / f32(TAPS)) * radiusTexels * texel;
        let theta = fi * GOLDEN_ANGLE + angleOffset;
        let off = vec2<f32>(cos(theta), sin(theta)) * rad;
        let cuv = clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0));
        sum += textureSampleCompareLevel(shadowMap, shadowSampler, cuv, depth);
    }
    return sum / f32(TAPS);
}

// --- Procedural Noise & Cloth Micro-Structure Helpers ---
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn valueNoise2D(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2D(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i: i32 = 0; i < 3; i = i + 1) {
        v += amp * valueNoise2D(q);
        q = q * 2.03 + vec2<f32>(17.1, 31.7);
        amp *= 0.5;
    }
    return v;
}

// Smooth C-infinity plain-weave pattern with exact analytic derivatives.
// Returns vec4(height, dHdu, dHdv, warpOverWeft in [0, 1]).
fn evalPlainWeave(coord: vec2<f32>, fade: f32) -> vec4<f32> {
    if (fade <= 0.001) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.5);
    }
    let u = coord.x;
    let v = coord.y;
    let cu = cos(TWO_PI * u);
    let su = sin(TWO_PI * u);
    let cv = cos(TWO_PI * v);
    let sv = sin(TWO_PI * v);
    let pu = cos(PI * u);
    let qu = sin(PI * u);
    let pv = cos(PI * v);
    let qv = sin(PI * v);

    let alt = 0.45 * pu * pv;
    let h = (0.25 * (cu + cv) + 0.5 * alt * (cu - cv)) * fade;
    let dHdu = (-0.5 * PI * su * (0.5 + alt) - 0.5 * PI * 0.45 * qu * pv * (cu - cv)) * fade;
    let dHdv = (-0.5 * PI * sv * (0.5 - alt) - 0.5 * PI * 0.45 * pu * qv * (cu - cv)) * fade;
    let warpTop = 0.5 + 0.5 * pu * pv * fade;
    return vec4<f32>(h, dHdu, dHdv, warpTop);
}

// Cotton jersey knit micro-structure (fine vertical wale columns + interlocking loops).
// Returns vec3(height, dHdu, dHdv).
fn evalJerseyKnit(coord: vec2<f32>, fade: f32) -> vec3<f32> {
    if (fade <= 0.001) {
        return vec3<f32>(0.0);
    }
    let u = coord.x;
    let v = coord.y;
    let cu = cos(TWO_PI * u);
    let su = sin(TWO_PI * u);
    let phi = TWO_PI * v + 0.58 * cu;
    let h = (0.55 * cu + 0.45 * cos(phi)) * fade;
    let dHdu = (-0.55 * TWO_PI * su + 0.45 * 0.58 * TWO_PI * su * sin(phi)) * fade;
    let dHdv = (-0.45 * TWO_PI * sin(phi)) * fade;
    return vec3<f32>(h, dHdu, dHdv);
}

// Perturb surface normal from analytic UV height gradient using screen-space derivatives
fn perturbNormalUV(
    N: vec3<f32>,
    dPosX: vec3<f32>,
    dPosY: vec3<f32>,
    dTexX: vec2<f32>,
    dTexY: vec2<f32>,
    dH: vec2<f32>,
    strength: f32,
) -> vec3<f32> {
    let det = dTexX.x * dTexY.y - dTexX.y * dTexY.x;
    if (abs(det) < 1.0e-10 || strength <= 0.0) {
        return N;
    }
    let invDet = 1.0 / det;
    var T = (dPosX * dTexY.y - dPosY * dTexX.y) * invDet;
    var B = (dPosY * dTexX.x - dPosX * dTexY.x) * invDet;
    T -= N * dot(N, T);
    B -= N * dot(N, B);
    let tLen = length(T);
    let bLen = length(B);
    if (tLen < 1.0e-6 || bLen < 1.0e-6) {
        return N;
    }
    T /= tLen;
    B /= bLen;
    return normalize(N - (T * dH.x + B * dH.y) * strength);
}

// --- Physically-Based BRDF Components ---

// Fujii qualitative Oren-Nayar rough diffuse (normalized so roughness=0 -> Lambert NdotL)
fn orenNayar(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    let NdotV = max(dot(N, V), 0.0);
    let s = dot(L, V) - NdotL * NdotV;
    let t = select(1.0, max(NdotL, NdotV), s > 0.0);
    let A = PI / (PI + (1.5707963 - 0.6666667) * roughness);
    let B = roughness * A;
    return NdotL * max(A + B * (s / max(t, 1.0e-4)), 0.0);
}

// Charlie inverted-Gaussian microfiber NDF (Estevez & Kulla 2017) + Ashikhmin visibility
fn charlieSheen(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    let NdotV = max(dot(N, V), 0.0);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    let H = normalize(L + V);
    let NdotH = clamp(dot(N, H), 0.0, 1.0);
    let invR = 1.0 / max(roughness, 0.08);
    let sin2h = max(1.0 - NdotH * NdotH, 0.0078125);
    let D = (2.0 + invR) * pow(sin2h, invR * 0.5) / TWO_PI;
    let vis = 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.2);
    return min(D * vis * NdotL, 0.9);
}

// GGX specular for solid dielectric / satin materials (silicone ball, sphere, wood tabletop)
fn ggxSpecular(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32, F0: f32) -> f32 {
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) {
        return 0.0;
    }
    let H = normalize(L + V);
    let NdotH = max(dot(N, H), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * denom * denom + 1.0e-5);
    let fresnel = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
    return min(D * fresnel * 0.24, 0.65) * NdotL;
}

// Exact IEC 61966-2-1 linear -> sRGB transfer
fn linearToSrgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(max(x, vec3<f32>(0.0031308)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

// --- Surface Pass ---
struct SurfaceVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) worldNormal: vec3<f32>,
    @location(2) restPos: vec3<f32>,
    @location(3) restNormal: vec3<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) @interpolate(flat) material: u32,
};

@vertex
fn surface_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) restPos: vec3<f32>,
    @location(3) restNormal: vec3<f32>,
    @builtin(vertex_index) id: u32,
    @builtin(instance_index) instance: u32,
) -> SurfaceVSOut {
    var out: SurfaceVSOut;
    out.worldPos = oriented(pos, instance);
    out.clipPos = r.viewProj * vec4<f32>(out.worldPos, 1.0);
    out.worldNormal = oriented(normal, instance);
    out.restPos = restPos;
    out.restNormal = restNormal;
    out.uv = vec2<f32>(0.0);
    out.material = 0u;

    if (r.sceneMeta.x == 1u) {
        // Cloth Sphere: 3 square sheets (materials 1..3) + rotating sphere (material 4)
        let n = max(r.sceneMeta.y, 2u);
        let local = id % (n * n);
        out.uv = vec2<f32>(f32(local % n), f32(local / n)) / f32(n - 1u);
        out.material = select(1u + id / (n * n), 4u, instance == 1u);
    } else if (r.sceneMeta.x == 2u) {
        // Manipulation: T-shirt (material 5) + tabletop (material 6)
        out.material = select(5u, 6u, instance == 2u);
    }
    return out;
}

@fragment
fn surface_fs(in: SurfaceVSOut, @builtin(front_facing) isFront: bool) -> @location(0) vec4<f32> {
    // Compute all screen-space derivatives in uniform control flow (WGSL requirement)
    let dPosX = dpdx(in.worldPos);
    let dPosY = dpdy(in.worldPos);
    let dUvX = dpdx(in.uv);
    let dUvY = dpdy(in.uv);
    let dRestX = dpdx(in.restPos);
    let dRestY = dpdy(in.restPos);

    let edge = min(in.uv, 1.0 - in.uv);
    let hem = min(edge.x, edge.y);
    let hemWidth = max(fwidth(hem), 0.0001);
    let checkUV = in.uv * 9.0;
    let checkWidth = max(fwidth(checkUV), vec2<f32>(0.0001));
    let fineWeaveUV = in.uv * 250.0;
    let fineWeaveFw = max(length(fwidth(fineWeaveUV)), 0.0001);

    // Rest-space knit coordinates for the 3D T-shirt (triplanar blended by restNormal)
    let restN = normalize(in.restNormal);
    let absRN = abs(restN);
    let knitScale = 340.0;
    let kUvY = in.restPos.xz * knitScale;
    let kUvZ = in.restPos.xy * knitScale;
    let kUvX = in.restPos.zy * knitScale;
    let dKnitY_x = dRestX.xz * knitScale;
    let dKnitY_y = dRestY.xz * knitScale;
    let dKnitZ_x = dRestX.xy * knitScale;
    let dKnitZ_y = dRestY.xy * knitScale;
    let dKnitX_x = dRestX.zy * knitScale;
    let dKnitX_y = dRestY.zy * knitScale;
    let fwKnitY = max(length(fwidth(kUvY)), 0.0001);
    let fwKnitZ = max(length(fwidth(kUvZ)), 0.0001);
    let fwKnitX = max(length(fwidth(kUvX)), 0.0001);

    let geomN = normalize(in.worldNormal);
    var N = select(-geomN, geomN, isFront);
    let V = normalize(r.cameraPos.xyz - in.worldPos);
    let L = normalize(r.lightDir.xyz);
    let L2 = normalize(vec3<f32>(-1.25, 0.95, -0.85));
    let Lrim = normalize(vec3<f32>(-0.4, 0.75, -1.1));

    let isDark = r.baseColor.w > 0.5;
    let skyCol = select(vec3<f32>(0.97, 0.98, 1.0), vec3<f32>(0.42, 0.46, 0.54), isDark);
    let gndCol = select(vec3<f32>(0.54, 0.50, 0.46), vec3<f32>(0.18, 0.18, 0.20), isDark);
    let keyCol = vec3<f32>(1.0, 0.975, 0.94);
    let fillCol = vec3<f32>(0.84, 0.90, 1.0);

    // Shadow sample with slope-scaled normal offset along geometric light-facing normal
    let lightFaceN = select(-geomN, geomN, dot(geomN, L) >= 0.0);
    let nDotLGeom = max(dot(lightFaceN, L), 0.0);
    let shadowOffset = lightFaceN * (0.0014 + 0.0022 * (1.0 - nDotLGeom));
    let isClothMat = (in.material >= 1u && in.material <= 3u) || in.material == 5u;
    let shadowRadius = select(2.1, 2.5, isClothMat);
    let shadow = sampleShadow(in.worldPos + shadowOffset, 0.0009, in.clipPos.xy, shadowRadius);

    // Contact AO against floor (y = 0) or tabletop (y = tableTopY when above table)
    let tableY = r.sceneExtra.w;
    let overTable = r.sceneMeta.x == 2u
        && in.material == 5u
        && abs(in.worldPos.x) < 0.42
        && abs(in.worldPos.z) < 0.42
        && in.worldPos.y >= tableY - 0.02;
    let contactHeight = select(in.worldPos.y, max(in.worldPos.y - tableY, 0.0), overTable);
    let contactAO = mix(select(0.76, 0.80, isClothMat), 1.0, smoothstep(0.0, 0.055, contactHeight));

    var color = vec3<f32>(0.0);

    if (in.material >= 1u && in.material <= 3u) {
        // --- Woven Linen / Cotton Sheets (Cloth Sphere) ---
        let dyes = array<vec3<f32>, 3>(
            vec3<f32>(0.44, 0.085, 0.042), // terracotta crimson
            vec3<f32>(0.78, 0.49, 0.17),   // warm ochre linen
            vec3<f32>(0.048, 0.27, 0.30),  // deep slate-teal
        );
        var albedo = dyes[in.material - 1u];

        // Fine anti-aliased plain weave + yarn micro-bump
        let weaveFade = 1.0 - smoothstep(0.22, 0.72, fineWeaveFw);
        let weave = evalPlainWeave(fineWeaveUV, weaveFade);

        // Subtle natural linen slub variation along warp & weft yarns
        let warpSlub = (valueNoise2D(vec2<f32>(in.uv.x * 110.0, in.uv.y * 7.0)) - 0.5) * 0.065;
        let weftSlub = (valueNoise2D(vec2<f32>(in.uv.x * 7.0, in.uv.y * 110.0)) - 0.5) * 0.065;
        let macroTone = (fbm2D(in.uv * 10.0) - 0.5) * 0.05;
        albedo *= 1.0 + macroTone + mix(weftSlub, warpSlub, weave.w) * (0.45 + 0.55 * weaveFade);

        // Subtle two-tone warp/weft yarn contrast & delicate thread micro-shadowing
        let yarnLight = mix(albedo * 0.94, mix(albedo, vec3<f32>(0.78, 0.74, 0.66), 0.10), weave.w);
        albedo = mix(albedo, yarnLight, 0.55 * weaveFade);
        albedo *= 1.0 + weave.x * 0.045;

        // Back side of woven fabric is slightly lighter/softer weft-dominant
        if (!isFront) {
            albedo = mix(albedo, vec3<f32>(0.68, 0.64, 0.58), 0.14);
        }

        // Woven plaid check lines (track shear clearly over the rotating sphere)
        let yarn = abs(fract(checkUV + 0.5) - 0.5);
        let check = 1.0 - smoothstep(vec2<f32>(0.004), 0.004 + checkWidth, yarn);
        albedo = mix(albedo, vec3<f32>(0.78, 0.73, 0.60), 0.22 * max(check.x, check.y));

        // Subtle running-stitch cream hem border
        let hemLine = 1.0 - smoothstep(0.0022, 0.0022 + hemWidth, abs(hem - 0.028));
        let stitchCoord = select(in.uv.x, in.uv.y, edge.x < edge.y) * 140.0;
        let stitchDash = smoothstep(-0.15, 0.25, cos(TWO_PI * stitchCoord));
        albedo = mix(albedo, vec3<f32>(0.90, 0.83, 0.67), hemLine * mix(0.52, 0.86, stitchDash));

        // Delicate linen weave micro-normal perturbation
        N = perturbNormalUV(N, dPosX, dPosY, dUvX * 250.0, dUvY * 250.0, weave.yz, 0.045);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.28;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.35, 1.0, shadow);

        // Oren-Nayar matte cloth diffuse + gentle wrap for rich, sculptural folds
        let diffKey = orenNayar(N, V, L, 0.88);
        let wrapKey = max((dot(N, L) + 0.20) / 1.20, 0.0);
        let softDiff = mix(diffKey, wrapKey, 0.24);
        let diffFill = orenNayar(N, V, L2, 0.88) * 0.18;

        // Subtle warm subsurface scatter at fold terminators & backlit edges
        let backScatter = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0) * (1.0 - 0.60 * max(dot(N, L), 0.0));
        let sssCol = pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.75));
        let sss = sssCol * (backScatter * 0.10 * shadow + max(wrapKey - diffKey, 0.0) * 0.12 * shadowFactor);

        // Charlie microfiber grazing sheen (soft velvety edges, zero rubbery GGX!)
        let sheenColor = mix(albedo, vec3<f32>(0.96, 0.94, 0.90), 0.45);
        let sheenKey = charlieSheen(N, V, L, 0.54) * 0.30 * mix(0.25, 1.0, shadow);
        let sheenRim = charlieSheen(N, V, Lrim, 0.60) * 0.13;
        let sheenEnv = pow(1.0 - NdotV, 3.0) * 0.095 * (0.40 + 0.60 * hemi);

        let diffuseAtten = 1.0 - min(sheenKey * 0.32 + sheenEnv * 0.35, 0.30);
        color = albedo * diffuseAtten * (ambient * contactAO + keyCol * softDiff * 0.88 * shadowFactor + fillCol * diffFill);
        color += sss * keyCol + sheenColor * (keyCol * sheenKey + skyCol * (sheenRim + sheenEnv) * contactAO);

    } else if (in.material == 5u) {
        // --- Heavyweight Cotton Jersey T-Shirt (Manipulation) ---
        var albedo = vec3<f32>(0.042, 0.225, 0.275);

        // Pick dominant rest-space projection axis for fine jersey knit bump
        let pickY = absRN.y >= absRN.x && absRN.y >= absRN.z;
        let pickZ = !pickY && absRN.z >= absRN.x;
        let knitUV = select(select(kUvX, kUvZ, pickZ), kUvY, pickY);
        let dKnitX = select(select(dKnitX_x, dKnitZ_x, pickZ), dKnitY_x, pickY);
        let dKnitY = select(select(dKnitX_y, dKnitZ_y, pickZ), dKnitY_y, pickY);
        let knitFw = select(select(fwKnitX, fwKnitZ, pickZ), fwKnitY, pickY);

        let knitFade = 1.0 - smoothstep(0.20, 0.68, knitFw);
        let knit = evalJerseyKnit(knitUV, knitFade);

        // Soft multi-scale heather cotton melange locked to restPos (organic cotton depth at all zooms)
        let triW = pow(absRN, vec3<f32>(4.0));
        let triNorm = triW / max(triW.x + triW.y + triW.z, 1.0e-5);
        let heatherCoarse =
            fbm2D(in.restPos.xz * 22.0) * triNorm.y +
            fbm2D(in.restPos.xy * 22.0) * triNorm.z +
            fbm2D(in.restPos.zy * 22.0) * triNorm.x;
        let heatherFine =
            valueNoise2D(in.restPos.xz * 120.0) * triNorm.y +
            valueNoise2D(in.restPos.xy * 120.0) * triNorm.z +
            valueNoise2D(in.restPos.zy * 120.0) * triNorm.x;
        let heather = (heatherCoarse - 0.5) * 0.095 + (heatherFine - 0.5) * 0.055;

        // Blend gentle cotton melange fleck into the dyed teal jersey
        albedo = mix(albedo, vec3<f32>(0.22, 0.35, 0.38), clamp(heather + 0.035, 0.0, 0.18));
        albedo *= 1.0 + knit.x * 0.032;

        // Inner side of the cotton jersey is slightly lighter/softer grey-teal
        if (!isFront) {
            albedo = mix(albedo, vec3<f32>(0.32, 0.42, 0.45), 0.24);
        }

        // Subtle fine cotton jersey micro-normal perturbation
        N = perturbNormalUV(N, dPosX, dPosY, dKnitX, dKnitY, knit.yz, 0.032);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.29;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.36, 1.0, shadow);

        // Oren-Nayar high-roughness cotton diffuse + controlled fold softness
        let diffKey = orenNayar(N, V, L, 0.92);
        let wrapKey = max((dot(N, L) + 0.22) / 1.22, 0.0);
        let softDiff = mix(diffKey, wrapKey, 0.26);
        let diffFill = orenNayar(N, V, L2, 0.92) * 0.19;

        // Gentle warm tabletop bounce on underside of lifted folds
        let tableBounce = max(-N.y, 0.0) * vec3<f32>(0.46, 0.34, 0.22) * 0.12 * smoothstep(0.30, 0.0, contactHeight);

        // Subsurface softness across thin cotton creases
        let backScatter = pow(clamp(dot(V, -L), 0.0, 1.0), 3.0) * (1.0 - 0.60 * max(dot(N, L), 0.0));
        let sssCol = pow(max(albedo, vec3<f32>(0.005)), vec3<f32>(0.78));
        let sss = sssCol * (backScatter * 0.09 * shadow + max(wrapKey - diffKey, 0.0) * 0.12 * shadowFactor);

        // Charlie cotton fuzz sheen (soft luminous grazing folds, zero glossy plastic dot!)
        let sheenColor = mix(albedo, vec3<f32>(0.88, 0.93, 0.95), 0.50);
        let sheenKey = charlieSheen(N, V, L, 0.56) * 0.32 * mix(0.25, 1.0, shadow);
        let sheenRim = charlieSheen(N, V, Lrim, 0.62) * 0.15;
        let sheenEnv = pow(1.0 - NdotV, 2.8) * 0.11 * (0.40 + 0.60 * hemi);

        let diffuseAtten = 1.0 - min(sheenKey * 0.32 + sheenEnv * 0.35, 0.30);
        color = albedo * diffuseAtten * (ambient * contactAO + keyCol * softDiff * 0.88 * shadowFactor + fillCol * diffFill + tableBounce);
        color += sss * keyCol + sheenColor * (keyCol * sheenKey + skyCol * (sheenRim + sheenEnv) * contactAO);

    } else if (in.material == 6u) {
        // --- Architectural Matte Oak Tabletop (Manipulation) ---
        let isTop = abs(restN.y) > 0.5;
        let woodUV = select(vec2<f32>(in.restPos.x + in.restPos.z, in.restPos.y), in.restPos.xz, isTop);
        let warp = fbm2D(woodUV * vec2<f32>(2.5, 14.0)) * 0.35;
        let rings = sin((woodUV.y * 28.0 + warp * 12.0) * PI) * 0.5 + 0.5;
        let fineGrain = valueNoise2D(woodUV * vec2<f32>(8.0, 95.0));
        let grain = mix(rings, fineGrain, 0.42);

        var albedo = mix(vec3<f32>(0.42, 0.30, 0.19), vec3<f32>(0.53, 0.40, 0.27), grain);
        // Subtle edge bevel framing near tabletop rim
        let rimDist = max(abs(in.restPos.x), abs(in.restPos.z));
        let bevelShade = mix(1.0, 0.88, smoothstep(0.386, 0.400, rimDist));
        albedo *= bevelShade;

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.35;
        let shadowFactor = mix(0.46, 1.0, shadow);
        let diffKey = max(dot(N, L), 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.18;
        let spec = ggxSpecular(N, V, L, 0.62, 0.03) * 0.45 * shadow;
        let floorAO = mix(0.78, 1.0, smoothstep(0.0, 0.05, in.worldPos.y));

        color = albedo * (ambient * floorAO + keyCol * diffKey * 0.88 * shadowFactor + fillCol * diffFill);
        color += keyCol * spec;

    } else if (in.material == 4u) {
        // --- Satin Anodized Rotating Sphere (Cloth Sphere) ---
        let local = vec3<f32>(
            r.sceneExtra.x * geomN.x - r.sceneExtra.y * geomN.z,
            geomN.y,
            r.sceneExtra.y * geomN.x + r.sceneExtra.x * geomN.z,
        );
        // Single meridian band and vermilion registration mark make the 360-deg turn clear
        let stripe = (1.0 - smoothstep(0.035, 0.055, abs(local.x))) * smoothstep(-0.02, 0.02, local.z);
        let mark = smoothstep(0.977, 0.983, dot(local, normalize(vec3<f32>(0.45, -0.44, 0.78))));
        let brush = (valueNoise2D(vec2<f32>(atan2(local.z, local.x) * 10.0, local.y * 85.0)) - 0.5) * 0.035;
        var albedo = mix(vec3<f32>(0.47, 0.55, 0.64), vec3<f32>(0.04, 0.067, 0.11), stripe);
        albedo = mix(albedo, vec3<f32>(0.70, 0.15, 0.038), mark) * (1.0 + brush);

        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.34;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.42, 1.0, shadow);
        let diffKey = max(dot(N, L), 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.20;
        let spec = ggxSpecular(N, V, L, 0.28, 0.055) * shadow;
        let rim = pow(1.0 - NdotV, 3.5) * 0.14 * (0.4 + 0.6 * hemi);

        color = albedo * (ambient * contactAO + keyCol * diffKey * 0.88 * shadowFactor + fillCol * diffFill);
        color += keyCol * spec + skyCol * rim * contactAO;

    } else {
        // --- Tactile Matte-Silicone Squishy Ball (Material 0) ---
        let albedo = r.baseColor.rgb;
        let hemi = 0.5 + 0.5 * N.y;
        let ambient = mix(gndCol, skyCol, hemi) * 0.34;
        let NdotV = max(dot(N, V), 0.0);
        let shadowFactor = mix(0.45, 1.0, shadow);
        let wrapDiff = max((dot(N, L) + 0.20) / 1.20, 0.0);
        let diffFill = max(dot(N, L2), 0.0) * 0.18;
        let spec = ggxSpecular(N, V, L, 0.36, 0.038) * shadow;
        let rim = pow(1.0 - NdotV, 3.2) * 0.14 * (0.4 + 0.6 * hemi);
        // Subtle warm silicone subsurface glow in deep shadow cavities
        let sss = vec3<f32>(0.92, 0.28, 0.10) * max(wrapDiff - max(dot(N, L), 0.0), 0.0) * 0.22 * shadowFactor;

        color = albedo * (ambient * contactAO + keyCol * wrapDiff * 0.88 * shadowFactor + fillCol * diffFill);
        color += sss + keyCol * spec + skyCol * rim * contactAO;
    }

    // Gentle ACES filmic tone map + exact sRGB encode
    color = (color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14);
    color = linearToSrgb(color);
    return vec4<f32>(color, 1.0);
}

// --- Studio Ground Plane Pass ---
struct GroundVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
};

@vertex
fn ground_vs(@builtin(vertex_index) vid: u32) -> GroundVSOut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.5, -1.5),
        vec2<f32>( 1.5, -1.5),
        vec2<f32>( 1.5,  1.5),
        vec2<f32>(-1.5, -1.5),
        vec2<f32>( 1.5,  1.5),
        vec2<f32>(-1.5,  1.5),
    );
    let scale = r.sceneExtra.z / 1.5;
    let c = corners[vid] * scale;
    let wp = vec3<f32>(c.x, 0.0, c.y);
    var out: GroundVSOut;
    out.clipPos = r.viewProj * vec4<f32>(wp, 1.0);
    out.worldPos = wp;
    return out;
}

@fragment
fn ground_fs(in: GroundVSOut) -> @location(0) vec4<f32> {
    let p = in.worldPos.xz;
    let dist = length(p);
    let fade = 1.0 - smoothstep(0.65, 1.48, dist);

    // Subtle metric grid every 10 cm (0.1 m) with anti-aliased derivatives
    let coord = p / 0.10;
    let grid = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2<f32>(1.0e-4));
    let line = 1.0 - min(min(grid.x, grid.y), 1.0);

    let shadow = sampleShadow(in.worldPos + vec3<f32>(0.0, 0.001, 0.0), 0.0007, in.clipPos.xy, 2.4);
    let isDark = r.baseColor.w > 0.5;
    let shadowStrength = select(0.28, 0.44, isDark);
    var lit = mix(1.0 - shadowStrength, 1.0, shadow);

    // Soft ambient occlusion around tabletop base in Manipulation mode
    if (r.sceneMeta.x == 2u) {
        let boxGap = max(abs(p) - vec2<f32>(0.40, 0.40), vec2<f32>(0.0));
        let tableDist = length(boxGap);
        lit *= mix(0.80, 1.0, smoothstep(0.0, 0.12, tableDist));
    }

    var base = mix(r.groundColor.rgb, r.gridColor.rgb, line * r.gridColor.a * fade);
    base *= lit;
    var color = mix(r.bgColor.rgb, base, fade);
    color = linearToSrgb(color);
    return vec4<f32>(color, 1.0);
}

// --- Live GPU Pull Tether Line Pass (rendered only while dragging in Pull mode) ---
@vertex
fn tether_vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let go = r.sceneMeta.z * 3u;
    let anchor = vec3<f32>(livePos[go], livePos[go + 1u], livePos[go + 2u]);
    let pt = select(r.grabTarget.xyz, anchor, vid == 0u);
    return r.viewProj * vec4<f32>(pt, 1.0);
}

@fragment
fn tether_fs() -> @location(0) vec4<f32> {
    return vec4<f32>(0.22, 0.52, 0.96, 0.92);
}
`,be=`
${M}
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> invRest: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> weights: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read_write> scalars: SimScalars;

fn position(vertex: u32) -> vec3<f32> {
    let i = 3u * vertex;
    return vec3<f32>(pos[i], pos[i + 1u], pos[i + 2u]);
}

fn writeCorner(corner: u32, g: vec3<f32>) {
    let i = 3u * corner;
    grad[i] = g.x;
    grad[i + 1u] = g.y;
    grad[i + 2u] = g.z;
}

fn normalDerivative(n: vec3<f32>, magnitude: f32, g: vec3<f32>) -> vec3<f32> {
    return (g - n * dot(n, g)) / magnitude;
}

@compute @workgroup_size(64)
fn shell_elasticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let element = gid.x;
    if (element == 0u) {
        atomicStore(&scalars.contribCount, 0u);
    }
    if (element >= arrayLength(&ids)) { return; }
    let v = ids[element];
    let x0 = position(v.x);
    let x1 = position(v.y);
    let x2 = position(v.z);
    let weight = weights[element];
    let corner = element * 4u;

    // Triangles come first. The columns of F map a rest tangent into world space.
    if (element < u.surfFaceCount) {
        let dm = invRest[element];
        let f0 = (x1 - x0) * dm.x + (x2 - x0) * dm.y;
        let f1 = (x1 - x0) * dm.z + (x2 - x0) * dm.w;
        let normal = cross(f0, f1);
        let ratio = max(length(normal), 1e-10);
        let pressure = (u.lam * (ratio - 1.0) - u.mu) / ratio;
        let p0 = weight * (u.mu * f0 + pressure * cross(f1, normal));
        let p1 = weight * (u.mu * f1 + pressure * cross(normal, f0));
        let g1 = p0 * dm.x + p1 * dm.z;
        let g2 = p0 * dm.y + p1 * dm.w;
        writeCorner(corner, -g1 - g2);
        writeCorner(corner + 1u, g1);
        writeCorner(corner + 2u, g2);
        return;
    }

    // Each remaining element is a hinge between two triangles sharing x2--x3.
    let x3 = position(v.w);
    let a = x2 - x0;
    let b = x3 - x0;
    let c = x3 - x1;
    let d = x2 - x1;
    let first = cross(a, b);
    let second = cross(c, d);
    let edge = x3 - x2;
    let al = length(first);
    let bl = length(second);
    let el = length(edge);
    var gi = vec3<f32>(0.0);
    var gj = gi;
    var gk = gi;
    var gl = gi;
    if (min(al, min(bl, el)) >= 1e-6) {
        let n1 = first / al;
        let n2 = second / bl;
        let tangent = edge / el;
        let crossed = cross(n1, n2);
        let cosine = dot(n1, n2);
        let sine = dot(tangent, crossed);
        let scale = weight * atan2(sine, cosine) / (cosine * cosine + sine * sine);
        let dc = -sine * scale;
        let ds = cosine * scale;
        let g1 = normalDerivative(n1, al, dc * n2 + ds * cross(n2, tangent));
        let g2 = normalDerivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
        let ge = normalDerivative(tangent, el, ds * crossed);
        let ga = cross(b, g1);
        let gb = cross(g1, a);
        let gc = cross(d, g2);
        let gd = cross(g2, c);
        gi = -ga - gb;
        gj = -gc - gd;
        gk = ga + gd - ge;
        gl = gb + gc + ge;
    }
    writeCorner(corner, gi);
    writeCorner(corner + 1u, gj);
    writeCorner(corner + 2u, gk);
    writeCorner(corner + 3u, gl);
}
`,q=null,xe=new WeakMap,Se=new WeakMap,Ce=new WeakMap,J=new WeakMap,we=new Map,Te=new Map;function Ee(){return q||=(async()=>{if(!navigator.gpu)throw Error(`WebGPU is not available in this browser. Open this page in Chrome, Edge, or Safari with WebGPU enabled to run the live GPU simulation.`);let e=await navigator.gpu.requestAdapter({powerPreference:`high-performance`});if(!e)throw Error(`No compatible WebGPU hardware adapter was found on this device.`);let t=e.info?.description||[e.info?.vendor,e.info?.architecture].filter(Boolean).join(` `)||`WebGPU`,n=e.features.has(`shader-f16`),r=await e.requestDevice({label:`nedo_shared_device`,requiredFeatures:n?[`shader-f16`]:[]}),i=navigator.gpu.getPreferredCanvasFormat();return r.addEventListener(`uncapturederror`,e=>{console.error(`[NeDO WebGPU Runtime Error]`,e.error?.message??e)}),r.lost.then(()=>{q=null}),{device:r,adapterLabel:t,useF16:n,format:i}})().catch(e=>{throw q=null,e}),q}function De(e,t){let n=xe.get(e);if(!n){let r=(t,n)=>e.createShaderModule({label:t,code:n}),i=(t,n)=>e.createComputePipelineAsync({label:n,layout:`auto`,compute:{module:t,entryPoint:n}}),a=r(`self_contact`,he),o=r(`damp_velocity`,me),s=r(`vertex_gather`,ge),c=r(`vertex_energy`,_e),l=r(`collision_control`,I),u=r(`collision_refit`,ae),d=r(`query_vt_ee`,oe),f=r(`dat_init_apply`,R),p=r(`dat_planar`,z),m=r(`free_rms`,V),h=r(`nn_encode_norm1`,se(le,t)),g=r(`nn_csr_mean`,se(ue,t)),_=r(`nn_block_heads`,se(U,t)),v=r(`nn_scale_head`,se(de,t)),y=r(`nn_propose`,fe);n=Promise.all([i(a,`self_contact_vt`),i(a,`self_contact_ee`),i(o,`damp_velocity`),i(s,`gather_gradients`),i(c,`vertex_energy_add`),i(u,`refit_snapshot`),i(l,`update_pair_dispatch`),i(l,`end_predictor_cycle`),i(d,`query_vt`),i(d,`query_ee`),i(f,`dat_init`),i(f,`dat_init_predictor`),i(f,`dat_apply_incremental`),i(f,`dat_commit_iteration`),i(f,`dat_apply_predictor`),i(p,`dat_truncate_vt`),i(p,`dat_truncate_ee`),i(m,`rms_finalize`),i(h,`nn_encode_norm1`),i(g,`nn_csr_mean`),i(_,`nn_block_and_heads`),i(v,`nn_scale_head`),i(y,`nn_propose_dat_init`)]).then(([e,t,n,r,i,a,o,s,c,l,u,d,f,p,m,h,g,_,v,y,b,x,S])=>({pContactVT:e,pContactEE:t,pDampVelocity:n,pGatherGrad:r,pVertexEnergy:i,pRefit:a,pUpdatePairs:o,pEndPredictor:s,pQueryVT:c,pQueryEE:l,pDatInit:u,pDatInitPred:d,pDatApply:f,pCommitIteration:p,pApplyPredictor:m,pDatTruncVT:h,pDatTruncEE:g,pRmsFinalize:_,pNnEncode:v,pNnCsrMean:y,pNnBlockHeads:b,pNnScale:x,pNnPropose:S})),xe.set(e,n)}return n}async function Oe(e,t,n){let r=b(t),i=Se.get(e);i||(i=new Map,Se.set(e,i));let a=i.get(t);if(!a){let n=e.createShaderModule({label:`prepare_finish_${t}`,code:pe(t)});a=Promise.all([e.createComputePipelineAsync({label:`prepare_step_${t}`,layout:`auto`,compute:{module:n,entryPoint:`prepare_step`}}),e.createComputePipelineAsync({label:`finish_step_${t}`,layout:`auto`,compute:{module:n,entryPoint:`finish_step`}})]).then(([e,t])=>({pPrepareStep:e,pFinishStep:t})),i.set(t,a)}let o=Ce.get(e);o||(o=new Map,Ce.set(e,o));let s=o.get(r);if(!s){let t=e.createShaderModule({label:r?`shell_elasticity`:`tet_elasticity`,code:r?be:W}),n=e.createShaderModule({label:r?`measure_step_shell`:`measure_step_tet`,code:G(!r)});s=Promise.all([e.createComputePipelineAsync({label:r?`shell_elasticity`:`tet_elasticity`,layout:`auto`,compute:{module:t,entryPoint:r?`shell_elasticity`:`tet_elasticity`}}),e.createComputePipelineAsync({label:r?`measure_step_shell`:`measure_step_tet`,layout:`auto`,compute:{module:n,entryPoint:`measure_step`}})]).then(([e,t])=>({pElasticity:e,pMeasureStep:t})),o.set(r,s)}let[c,l,u]=await Promise.all([De(e,n),a,s]);return{...c,...l,...u}}function ke(e,t){let n=J.get(e);if(!n){let r=e.createShaderModule({label:`surface_normals`,code:ve}),i=e.createShaderModule({label:`scene_render`,code:ye}),a={arrayStride:24,attributes:[{format:`float32x3`,offset:0,shaderLocation:0},{format:`float32x3`,offset:12,shaderLocation:1}]},o={arrayStride:24,attributes:[{format:`float32x3`,offset:0,shaderLocation:2},{format:`float32x3`,offset:12,shaderLocation:3}]},s=e=>({label:`shadow_${e}`,layout:`auto`,vertex:{module:i,entryPoint:`shadow_vs`,buffers:[{arrayStride:24,attributes:[{format:`float32x3`,offset:0,shaderLocation:0}]}]},primitive:{topology:`triangle-list`,cullMode:e},depthStencil:{format:`depth32float`,depthWriteEnabled:!0,depthCompare:`less`,depthBias:2,depthBiasSlopeScale:2}}),c=e=>({label:`surface_${e}`,layout:`auto`,vertex:{module:i,entryPoint:`surface_vs`,buffers:[a,o]},fragment:{module:i,entryPoint:`surface_fs`,targets:[{format:t}]},primitive:{topology:`triangle-list`,cullMode:e},depthStencil:{format:`depth24plus`,depthWriteEnabled:!0,depthCompare:`less`},multisample:{count:4}});n=Promise.all([e.createComputePipelineAsync({label:`compute_face_normals`,layout:`auto`,compute:{module:r,entryPoint:`compute_face_normals`}}),e.createComputePipelineAsync({label:`gather_vertex_normals`,layout:`auto`,compute:{module:r,entryPoint:`gather_vertex_normals`}}),e.createRenderPipelineAsync(s(`none`)),e.createRenderPipelineAsync(s(`back`)),e.createRenderPipelineAsync(c(`none`)),e.createRenderPipelineAsync(c(`back`)),e.createRenderPipelineAsync({label:`ground_pipeline`,layout:`auto`,vertex:{module:i,entryPoint:`ground_vs`},fragment:{module:i,entryPoint:`ground_fs`,targets:[{format:t}]},primitive:{topology:`triangle-list`,cullMode:`none`},depthStencil:{format:`depth24plus`,depthWriteEnabled:!0,depthCompare:`less`},multisample:{count:4}}),e.createRenderPipelineAsync({label:`tether_pipeline`,layout:`auto`,vertex:{module:i,entryPoint:`tether_vs`},fragment:{module:i,entryPoint:`tether_fs`,targets:[{format:t,blend:{color:{srcFactor:`src-alpha`,dstFactor:`one-minus-src-alpha`},alpha:{srcFactor:`one`,dstFactor:`one-minus-src-alpha`}}}]},primitive:{topology:`line-list`},depthStencil:{format:`depth24plus`,depthWriteEnabled:!1,depthCompare:`always`},multisample:{count:4}})]).then(([e,t,n,r,i,a,o,s])=>({pFaceNormals:e,pVertNormals:t,pShadowDouble:n,pShadowBack:r,pSurfaceDouble:i,pSurfaceBack:a,pGround:o,pTether:s})),J.set(e,n)}return n}function Ae(e){let t=we.get(e);return t||(t=c(e).catch(t=>{throw we.delete(e),t}),we.set(e,t)),t}function je(e,t){let n=`${e}:${t??``}`,r=Te.get(n);return r||(r=(async()=>e===`cloth`?A():e===`manipulation`?j(t):O(await s(t)))().catch(e=>{throw Te.delete(n),e}),Te.set(n,r)),r}var Y=2048;function Me(e,t,n,r,i){let a=1/Math.tan(t*.5),o=1/(r-i);e.fill(0),e[0]=a/n,e[5]=a,e[10]=i*o,e[11]=-1,e[14]=i*r*o}function Ne(e,t,n,r,i,a){let o=new Float32Array(16);return o[0]=2/(t-e),o[5]=2/(r-n),o[10]=1/(i-a),o[12]=(e+t)/(e-t),o[13]=(n+r)/(n-r),o[14]=i/(i-a),o[15]=1,o}function Pe(e,t,n){let r=t[0]-n[0],i=t[1]-n[1],a=t[2]-n[2],o=Math.hypot(r,i,a)||1;r/=o,i/=o,a/=o;let s=a,c=0,l=-r,u=Math.hypot(s,c,l)||1;s/=u,c/=u,l/=u;let d=i*l-a*c,f=a*s-r*l,p=r*c-i*s;e[0]=s,e[1]=d,e[2]=r,e[3]=0,e[4]=c,e[5]=f,e[6]=i,e[7]=0,e[8]=l,e[9]=p,e[10]=a,e[11]=0,e[12]=-(s*t[0]+c*t[1]+l*t[2]),e[13]=-(d*t[0]+f*t[1]+p*t[2]),e[14]=-(r*t[0]+i*t[1]+a*t[2]),e[15]=1}function Fe(e,t,n){for(let r=0;r<4;r++){let i=r*4,a=n[i],o=n[i+1],s=n[i+2],c=n[i+3];e[i]=t[0]*a+t[4]*o+t[8]*s+t[12]*c,e[i+1]=t[1]*a+t[5]*o+t[9]*s+t[13]*c,e[i+2]=t[2]*a+t[6]*o+t[10]*s+t[14]*c,e[i+3]=t[3]*a+t[7]*o+t[11]*s+t[15]*c}}function X(e){return e<=.04045?e/12.92:((e+.055)/1.055)**2.4}var Ie={bgSrgb:[.957,.945,.918],bgLin:[X(.957),X(.945),X(.918)],gndLin:[X(.885),X(.882),X(.875)],gridLin:[X(.68),X(.69),X(.71),.38]},Z={bgSrgb:[.115,.117,.125],bgLin:[X(.115),X(.117),X(.125)],gndLin:[X(.165),X(.168),X(.18)],gridLin:[X(.32),X(.33),X(.36),.34]},Q=[X(.886),X(.439),X(.227)];function Le(e){let t=Math.cos(e.elevation);return[e.target[0]+e.distance*t*Math.sin(e.azimuth),e.target[1]+e.distance*Math.sin(e.elevation),e.target[2]+e.distance*t*Math.cos(e.azimuth)]}function Re(e,t,n,r){let i=Le(e),a=e.target[0]-i[0],o=e.target[1]-i[1],s=e.target[2]-i[2],c=Math.hypot(a,o,s)||1;a/=c,o/=c,s/=c;let l=-s,u=0,d=a,f=Math.hypot(l,u,d)||1;l/=f,u/=f,d/=f;let p=u*s-d*o,m=d*a-l*s,h=l*o-u*a,g=Math.tan(e.fovY*.5),_=n*t*g,v=r*g,y=a+l*_+p*v,b=o+u*_+m*v,x=s+d*_+h*v,S=Math.hypot(y,b,x)||1;return{origin:i,dir:[y/S,b/S,x/S]}}function ze(e,t){let n=(t,n)=>{let r=e.createBuffer({size:Math.max(16,t.byteLength+3&-4),usage:n|GPUBufferUsage.COPY_DST});return e.queue.writeBuffer(r,0,t),r};return{vertices:n(t.renderVertices,GPUBufferUsage.VERTEX),indices:n(t.indices,GPUBufferUsage.INDEX),count:t.indices.length}}function Be(e){let{restPositions:t,surfaceIds:n,surfaceFacesLocal:r,surfaceVertexCount:i,surfaceFaceCount:a}=e.mesh,o=new Float32Array(i*6);for(let e=0;e<i;e++){let r=n[e]*3,i=e*6;o[i]=t[r],o[i+1]=t[r+1],o[i+2]=t[r+2]}for(let e=0;e<a;e++){let t=e*3,n=r[t],i=r[t+1],a=r[t+2],s=n*6,c=i*6,l=a*6,u=o[c]-o[s],d=o[c+1]-o[s+1],f=o[c+2]-o[s+2],p=o[l]-o[s],m=o[l+1]-o[s+1],h=o[l+2]-o[s+2],g=d*h-f*m,_=f*p-u*h,v=u*m-d*p;o[s+3]+=g,o[s+4]+=_,o[s+5]+=v,o[c+3]+=g,o[c+4]+=_,o[c+5]+=v,o[l+3]+=g,o[l+4]+=_,o[l+5]+=v}for(let e=0;e<i;e++){let t=e*6,n=o[t+3],r=o[t+4],i=o[t+5],a=Math.hypot(n,r,i);a>1e-12?(o[t+3]=n/a,o[t+4]=r/a,o[t+5]=i/a):(o[t+3]=0,o[t+4]=1,o[t+5]=0)}return o}var Ve=class e{device;context;format;solver;pipelines;isThinShell;bodyMesh;bodyInstance;normUniformBuf;faceNormalsBuf;renderVertsBuf;restVertsBuf;renderUniformBuf;bgFaceNormals;bgVertNormals;shadowTex;shadowView;shadowSampler;bgShadowDouble;bgShadowBack;bgSurfaceDouble;bgSurfaceBack;bgGround;bgTether;msaaTex=null;msaaView=null;depthTex=null;depthView=null;renderedPositionVersion=-1;texW=0;texH=0;wgFaces;wgSurfVerts;lightViewProj;lightDir;viewMat=new Float32Array(16);projMat=new Float32Array(16);viewProjMat=new Float32Array(16);uniformAB=new ArrayBuffer(272);ub=new Float32Array(this.uniformAB);ubU32=new Uint32Array(this.uniformAB);eyeScratch=[0,0,0];static async create(t,n,r){let i=await ke(n.device,r);return new e(t,n,r,i)}constructor(e,t,n,r){this.device=t.device,this.solver=t,this.format=n,this.pipelines=r,this.isThinShell=b(t.scene),t.mesh.scene===`cloth`?(this.bodyMesh=ze(this.device,t.mesh.sphere),this.bodyInstance=1):t.mesh.scene===`manipulation`?(this.bodyMesh=ze(this.device,t.mesh.table),this.bodyInstance=2):(this.bodyMesh=null,this.bodyInstance=0);let i=e.getContext(`webgpu`);if(!i)throw Error(`Could not acquire WebGPU canvas context`);this.context=i,this.context.configure({device:this.device,format:this.format,alphaMode:`opaque`});let a=t.mesh.surfaceFaceCount,o=t.mesh.surfaceVertexCount;this.wgFaces=Math.ceil(a/64),this.wgSurfVerts=Math.ceil(o/64),this.normUniformBuf=this.device.createBuffer({label:`normUniforms`,size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),this.device.queue.writeBuffer(this.normUniformBuf,0,new Uint32Array([a,o,0,0])),this.faceNormalsBuf=this.device.createBuffer({label:`faceNormals`,size:a*12,usage:GPUBufferUsage.STORAGE}),this.renderVertsBuf=this.device.createBuffer({label:`renderVerts`,size:o*24,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.VERTEX});let s=Be(t);this.restVertsBuf=this.device.createBuffer({label:`restVerts`,size:s.byteLength,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST}),this.device.queue.writeBuffer(this.restVertsBuf,0,s),this.bgFaceNormals=this.device.createBindGroup({layout:r.pFaceNormals.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.normUniformBuf}},{binding:1,resource:{buffer:t.posBuf}},{binding:2,resource:{buffer:t.surfaceIdsBuf}},{binding:3,resource:{buffer:t.surfaceFacesLocalBuf}},{binding:6,resource:{buffer:this.faceNormalsBuf}}]}),this.bgVertNormals=this.device.createBindGroup({layout:r.pVertNormals.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.normUniformBuf}},{binding:1,resource:{buffer:t.posBuf}},{binding:2,resource:{buffer:t.surfaceIdsBuf}},{binding:4,resource:{buffer:t.surfVFaceRowPtrBuf}},{binding:5,resource:{buffer:t.surfVFaceIdsBuf}},{binding:6,resource:{buffer:this.faceNormalsBuf}},{binding:7,resource:{buffer:this.renderVertsBuf}}]});let c=T[t.scene],l=1.45,u=3.1,d=1.95,f=Math.hypot(l,u,d);this.lightDir=[l/f,u/f,d/f];let p=new Float32Array(16);Pe(p,[l,u,d],[0,c.shadowCenterY,0]);let m=c.shadowHalfExtent,h=Ne(-m,m,-m,m,.4,6.5);this.lightViewProj=new Float32Array(16),Fe(this.lightViewProj,h,p),this.shadowTex=this.device.createTexture({label:`shadowMap`,size:[Y,Y],format:`depth32float`,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING}),this.shadowView=this.shadowTex.createView(),this.shadowSampler=this.device.createSampler({compare:`less`,magFilter:`linear`,minFilter:`linear`}),this.renderUniformBuf=this.device.createBuffer({label:`renderUniforms`,size:272,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),this.bgShadowDouble=this.device.createBindGroup({layout:r.pShadowDouble.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}}]}),this.bgShadowBack=this.device.createBindGroup({layout:r.pShadowBack.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}}]}),this.bgSurfaceDouble=this.device.createBindGroup({layout:r.pSurfaceDouble.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}},{binding:1,resource:this.shadowView},{binding:2,resource:this.shadowSampler}]}),this.bgSurfaceBack=this.device.createBindGroup({layout:r.pSurfaceBack.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}},{binding:1,resource:this.shadowView},{binding:2,resource:this.shadowSampler}]}),this.bgGround=this.device.createBindGroup({layout:r.pGround.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}},{binding:1,resource:this.shadowView},{binding:2,resource:this.shadowSampler}]}),this.bgTether=this.device.createBindGroup({layout:r.pTether.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.renderUniformBuf}},{binding:3,resource:{buffer:t.posBuf}}]}),this.ub.set(this.lightViewProj,16),this.ub[36]=this.lightDir[0],this.ub[37]=this.lightDir[1],this.ub[38]=this.lightDir[2],this.ub[39]=1/Y,this.ub[52]=Q[0],this.ub[53]=Q[1],this.ub[54]=Q[2]}ensureAttachments(e,t){this.texW===e&&this.texH===t&&this.msaaView&&this.depthView||(this.msaaTex?.destroy(),this.depthTex?.destroy(),this.texW=e,this.texH=t,this.msaaTex=this.device.createTexture({label:`msaaColor`,size:[e,t],sampleCount:4,format:this.format,usage:GPUTextureUsage.RENDER_ATTACHMENT}),this.msaaView=this.msaaTex.createView(),this.depthTex=this.device.createTexture({label:`msaaDepth`,size:[e,t],sampleCount:4,format:`depth24plus`,usage:GPUTextureUsage.RENDER_ATTACHMENT}),this.depthView=this.depthTex.createView())}render(e,t,n,r){if(t<=0||n<=0)return;this.ensureAttachments(t,n);let i=Math.cos(e.elevation),a=this.eyeScratch;a[0]=e.target[0]+e.distance*i*Math.sin(e.azimuth),a[1]=e.target[1]+e.distance*Math.sin(e.elevation),a[2]=e.target[2]+e.distance*i*Math.cos(e.azimuth),Pe(this.viewMat,a,e.target),Me(this.projMat,e.fovY,t/n,.05,25),Fe(this.viewProjMat,this.projMat,this.viewMat);let o=r?Z:Ie,s=this.ub,c=this.ubU32;if(s.set(this.viewProjMat,0),s[32]=a[0],s[33]=a[1],s[34]=a[2],s[35]=1,s[40]=o.bgLin[0],s[41]=o.bgLin[1],s[42]=o.bgLin[2],s[43]=1,s[44]=o.gndLin[0],s[45]=o.gndLin[1],s[46]=o.gndLin[2],s[47]=1,s[48]=o.gridLin[0],s[49]=o.gridLin[1],s[50]=o.gridLin[2],s[51]=o.gridLin[3],s[55]=+!!r,s[56]=this.solver.grab.target[0],s[57]=this.solver.grab.target[1],s[58]=this.solver.grab.target[2],s[59]=+!!this.solver.grab.active,this.solver.scene===`cloth`){let e=h(this.solver.stepCount*this.solver.params.timestep);c[60]=1,c[61]=31,c[62]=this.solver.grab.vertex,c[63]=0,s[64]=Math.cos(e),s[65]=Math.sin(e),s[66]=p/2,s[67]=0}else this.solver.scene===`manipulation`?(c[60]=2,c[61]=0,c[62]=this.solver.grab.vertex,c[63]=0,s[64]=1,s[65]=0,s[66]=1.5,s[67]=y):(c[60]=0,c[61]=0,c[62]=this.solver.grab.vertex,c[63]=0,s[64]=1,s[65]=0,s[66]=1.5,s[67]=0);this.device.queue.writeBuffer(this.renderUniformBuf,0,this.uniformAB);let l=this.device.createCommandEncoder({label:`render_frame`}),u=this.solver.mesh.surfaceFaceCount*3,d=this.pipelines;if(this.renderedPositionVersion!==this.solver.positionVersion){let e=l.beginComputePass({label:`surface_normals`});e.setPipeline(d.pFaceNormals),e.setBindGroup(0,this.bgFaceNormals),e.dispatchWorkgroups(this.wgFaces),e.setPipeline(d.pVertNormals),e.setBindGroup(0,this.bgVertNormals),e.dispatchWorkgroups(this.wgSurfVerts),e.end();let t=l.beginRenderPass({label:`shadow_pass`,colorAttachments:[],depthStencilAttachment:{view:this.shadowView,depthClearValue:1,depthLoadOp:`clear`,depthStoreOp:`store`}});t.setPipeline(this.isThinShell?d.pShadowDouble:d.pShadowBack),t.setBindGroup(0,this.isThinShell?this.bgShadowDouble:this.bgShadowBack),t.setVertexBuffer(0,this.renderVertsBuf),t.setIndexBuffer(this.solver.surfaceFacesLocalBuf,`uint32`),t.drawIndexed(u),this.bodyMesh&&(this.isThinShell&&(t.setPipeline(d.pShadowBack),t.setBindGroup(0,this.bgShadowBack)),t.setVertexBuffer(0,this.bodyMesh.vertices),t.setIndexBuffer(this.bodyMesh.indices,`uint16`),t.drawIndexed(this.bodyMesh.count,1,0,0,this.bodyInstance)),t.end(),this.renderedPositionVersion=this.solver.positionVersion}let f=this.context.getCurrentTexture().createView(),m=l.beginRenderPass({label:`main_pass`,colorAttachments:[{view:this.msaaView,resolveTarget:f,clearValue:{r:o.bgSrgb[0],g:o.bgSrgb[1],b:o.bgSrgb[2],a:1},loadOp:`clear`,storeOp:`discard`}],depthStencilAttachment:{view:this.depthView,depthClearValue:1,depthLoadOp:`clear`,depthStoreOp:`discard`}});m.setPipeline(d.pGround),m.setBindGroup(0,this.bgGround),m.draw(6),m.setPipeline(this.isThinShell?d.pSurfaceDouble:d.pSurfaceBack),m.setBindGroup(0,this.isThinShell?this.bgSurfaceDouble:this.bgSurfaceBack),m.setVertexBuffer(0,this.renderVertsBuf),m.setVertexBuffer(1,this.restVertsBuf),m.setIndexBuffer(this.solver.surfaceFacesLocalBuf,`uint32`),m.drawIndexed(u),this.bodyMesh&&(this.isThinShell&&(m.setPipeline(d.pSurfaceBack),m.setBindGroup(0,this.bgSurfaceBack)),m.setVertexBuffer(0,this.bodyMesh.vertices),m.setVertexBuffer(1,this.bodyMesh.vertices),m.setIndexBuffer(this.bodyMesh.indices,`uint16`),m.drawIndexed(this.bodyMesh.count,1,0,0,this.bodyInstance)),this.solver.grab.active&&this.solver.grab.vertex<this.solver.mesh.vertexCount&&(m.setPipeline(d.pTether),m.setBindGroup(0,this.bgTether),m.draw(2)),m.end(),this.device.queue.submit([l.finish()])}destroy(){this.bodyMesh?.vertices.destroy(),this.bodyMesh?.indices.destroy(),this.msaaTex?.destroy(),this.depthTex?.destroy(),this.shadowTex.destroy(),this.normUniformBuf.destroy(),this.faceNormalsBuf.destroy(),this.renderVertsBuf.destroy(),this.restVertsBuf.destroy(),this.renderUniformBuf.destroy(),this.context.unconfigure()}},He=(function(){let e=typeof document<`u`&&document.createElement(`link`).relList;return e&&e.supports&&e.supports(`modulepreload`)?`modulepreload`:`preload`})(),Ue=function(e){return`/`+e},We={},Ge=function(e){return e.pathname.endsWith(`.css`)},Ke=function(e,t,n){if(t in e)return e[t];let r=n();if(!r){e[t]=void 0;return}let i=r.then(()=>{e[t]=void 0},n=>{throw e[t]=void 0,n});return e[t]=i,i},qe=function(e,t,n){let r=Promise.resolve();if(t&&t.length>0){let e,i=document.querySelector(`meta[property=csp-nonce]`),a=i?.nonce||i?.getAttribute(`nonce`);function o(e){return Promise.all(e.map(e=>Promise.resolve(e).then(e=>({status:`fulfilled`,value:e}),e=>({status:`rejected`,reason:e}))))}function s(e){return import.meta.resolve?new URL(import.meta.resolve(e)):new URL(e,import.meta.url)}r=o(t.map(t=>{t=Ue(t,n);let r=s(t),i=Ge(r);return Ke(We,r.href,()=>{if(e===void 0){e={all:new Set,styles:new Set};let t=document.getElementsByTagName(`link`);for(let n=t.length-1;n>=0;n--){let r=t[n];e.all.add(r.href),r.rel===`stylesheet`&&e.styles.add(r.href)}}if((i?e.styles:e.all).has(r.href))return;let t=document.createElement(`link`);if(t.rel=i?`stylesheet`:He,i||(t.as=`script`),t.crossOrigin=``,t.href=r.href,a&&t.setAttribute(`nonce`,a),document.head.appendChild(t),i)return new Promise((e,n)=>{let i=a=>{t.removeEventListener(`load`,i),t.removeEventListener(`error`,i),a.type===`error`?n(Error(`Unable to preload CSS for ${r}`)):e(a)};t.addEventListener(`load`,i),t.addEventListener(`error`,i)})})}).filter(e=>e!==void 0))}function i(e){let t=new Event(`vite:preloadError`,{cancelable:!0});if(t.payload=e,window.dispatchEvent(t),!t.defaultPrevented)throw e}return r.then(t=>{for(let e of t||[])e.status===`rejected`&&i(e.reason);return e().catch(i)})};function Je({root:e,meshUrl:t,weightsUrl:n,halfWeightsUrl:r}){let i=x(e.dataset.nedoDemo),a=T[i],o=i===`manipulation`,s=i===`cloth`,c=a.isShell,l=a.endTime,u=e.querySelector(`[data-role='canvas']`),d=e.querySelector(`[data-role='overlay']`),f=e.querySelector(`[data-role='overlay-text']`),p=e.querySelector(`[data-role='fallback']`),m=e.querySelector(`[data-role='fallback-reason']`),g=e.querySelector(`[data-action='toggle-play']`),_=e.querySelector(`[data-action='step']`),v=e.querySelector(`[data-action='reset']`),b=e.querySelector(`[data-action='reset-view']`),S=e.querySelector(`[data-action='zoom-in']`),C=e.querySelector(`[data-action='zoom-out']`),w=Array.from(e.querySelectorAll(`[data-mode]`)),E=Array.from(e.querySelectorAll(`[data-iters]`)),D=Array.from(e.querySelectorAll(`[data-damping]`)),ee=Array.from(e.querySelectorAll(`[data-mesh-res]`)),O=Array.from(e.querySelectorAll(`[data-young]`)),te={};for(let e of ee)e.dataset.meshRes&&e.dataset.meshUrl&&(te[e.dataset.meshRes]=e.dataset.meshUrl);let k=e.dataset.meshDefault||`3k`,A=e.querySelector(`[data-role='hud-dot']`),ne=e.querySelector(`[data-role='hud-time']`),re=e.querySelector(`[data-role='hud-perf']`),j=e.querySelector(`[data-role='stat-mesh']`),M=e.querySelector(`[data-role='stat-contacts']`),N=e.querySelector(`[data-role='stat-residual']`),P=e.querySelector(`[data-role='stat-motion']`),ie=e.querySelector(`[data-role='stat-gpu']`),F=!1,I=!1,ae=!1,oe=!1,L=!1,R=!1,z=!1,se=a.defaultMode,B=null,V=null,H=null,ce=null,le=null,ue=null,U=!1,de=0,fe=null,pe=null,me=null,W=a.camera,G={...W,target:[...W.target]},K={...W,target:[...W.target]},he=0,ge=window.matchMedia(`(prefers-color-scheme: dark)`),_e=ge.matches,ve=e=>{_e=e.matches,$()};ge.addEventListener(`change`,ve);let ye=1,be=1,q=0,xe=!1,Se=!1,Ce=10,J=0,we=0,Te=0,De=0,Oe=0,ke=null,Y=null,Me=0,Ne=0,Pe=1.5,Fe=[0,y,0],X=[0,y,0],Ie=!1,Z=!1,Q=e=>{Z=!0,d.hidden=!0,m.textContent=e,p.hidden=!1,g.disabled=!0,_.disabled=!0,v.disabled=!0},Le=()=>{let e=I&&!Z&&!U&&!L&&oe&&!document.hidden;g.textContent=R?`Replay`:L?`Play`:`Pause`,g.setAttribute(`aria-pressed`,String(!L)),A.dataset.state=U?`loading`:e?`running`:I?`paused`:`loading`,_.disabled=Z||!I||U||!L||R},ze=e=>{se=e;for(let t of w){let n=t.dataset.mode===e;t.setAttribute(`aria-pressed`,String(n)),t.classList.toggle(`is-active`,n)}u.dataset.cursor=e},Be=e=>{B&&(B.params.iterations=e);for(let t of E){let n=Number(t.dataset.iters)===e;t.setAttribute(`aria-pressed`,String(n)),t.classList.toggle(`is-active`,n)}},He=e=>{B&&(B.params.damping=e,B.uploadUniforms());for(let t of D){let n=t.dataset.damping===e;t.setAttribute(`aria-pressed`,String(n)),t.classList.toggle(`is-active`,n)}},Ue=e=>{B&&(B.params.youngModulus=e,B.uploadUniforms());for(let t of O){let n=Number(t.dataset.young)===e;t.setAttribute(`aria-pressed`,String(n)),t.classList.toggle(`is-active`,n)}},We=e=>{for(let t of ee){let n=t.dataset.meshRes===e;t.setAttribute(`aria-pressed`,String(n)),t.classList.toggle(`is-active`,n)}},Ge=()=>{we=0,Te=0,De=0},Ke=e=>{let t=te[e];if(!t||F||Z||e===k&&!U||(k=e,We(e),!I||!H||!le||!ue||!ce))return;let n=++de;U=!0,window.cancelAnimationFrame(Oe),Oe=0,et(),ke=null,Y=null,u.classList.remove(`is-dragging`),Le();let r=window.setTimeout(()=>{!F&&U&&n===de&&(f.textContent=`Loading ${e.toUpperCase()} T-shirt mesh…`,d.hidden=!1,d.classList.remove(`is-hidden`))},120),a=fe,o=(async()=>{try{let e=je(i,t);await Promise.all([e,pe,me,a]);let r=await e;if(F||Z||n!==de)return;let o=B?{...B.params}:void 0;V?.destroy(),V=null,B?.destroy(),B=null,H.pushErrorScope(`validation`);let s=await ue.create(H,r,le,o);if(F||Z||n!==de){s.destroy(),await H.popErrorScope();return}let c=await Ve.create(u,s,ce);if(F||Z||n!==de){c.destroy(),s.destroy(),await H.popErrorScope();return}Ye(),c.render(G,ye,be,_e);let l=await H.popErrorScope();if(F||Z||n!==de){c.destroy(),s.destroy();return}if(l){c.destroy(),s.destroy(),console.error(`[NeDO WebGPU Validation Error]`,l.message),Q(`WebGPU shader/pipeline error: ${l.message}`);return}B=s,V=c,q++,Se=!1,z=!1,R=!1,J=0,Ge(),j&&(j.textContent=`${r.vertexCount.toLocaleString()} verts · ${r.surfaceFaceCount.toLocaleString()} tris`),Je()}catch(e){!F&&n===de&&(console.error(`[NeDO WebGPU Mesh Switch Error]`,e),Q(e instanceof Error?e.message:`Failed to switch mesh resolution.`))}finally{window.clearTimeout(r),n===de&&(U=!1,!F&&!Z&&(d.classList.add(`is-hidden`),window.setTimeout(()=>{!F&&!U&&(d.hidden=!0)},240),bt()))}})();fe=o.finally(()=>{fe===o&&(fe=null)})},Je=()=>{if(!B)return;let e=B.diagnostics,t=B.stepCount*B.params.timestep;if(ne.textContent=`t = ${t.toFixed(2)} s`,J>0){let e=J*B.params.iterations;re.textContent=`${e.toFixed(e<10?2:1)} ms/step`}let n=e.vtPairs>=1e3?`${(e.vtPairs/1e3).toFixed(1)}K`:String(e.vtPairs),r=e.eePairs>=1e3?`${(e.eePairs/1e3).toFixed(1)}K`:String(e.eePairs);M.textContent=`VT ${n} · EE ${r}`,N.textContent=e.gradRms>0?e.gradRms.toExponential(2):`—`,P.textContent=o?`${e.maxSpeed.toFixed(2)} m/s`:s?`${Math.round(h(t)*180/Math.PI)}° / 360°`:String(e.invertedTets)},Ye=()=>{let e=u.getBoundingClientRect(),t=Math.min(window.devicePixelRatio||1,2),n=Math.max(1,Math.round(e.width*t)),r=Math.max(1,Math.round(e.height*t));(n!==ye||r!==be)&&(ye=n,be=r,u.width=n,u.height=r,c&&(G.fovY=2*Math.atan(Math.tan(W.fovY/2)*Math.max(1,1.5*r/n))),$())},Xe=new ResizeObserver(Ye);Xe.observe(u),Ye();let Ze=async()=>{if(!(I||ae||F||Z)){ae=!0;try{f.textContent=`Acquiring WebGPU device…`;let e=await Ee();if(F)return;H=e.device,ce=e.format,ie.textContent=`${e.adapterLabel} · ${e.useF16?`FP16`:`FP32`}`,H.lost.then(e=>{!F&&e.reason!==`destroyed`&&Q(`WebGPU device lost (${e.message||e.reason}). Reload the page to restart.`)}),f.textContent=`Loading mesh & 9D NeDO weights…`;let s=k,l=o&&te[s]||t,[p,m,{DEFAULT_SIM_PARAMS:h,NedoSolver:_}]=await Promise.all([je(i,l),Ae(e.useF16&&r?r:n),qe(()=>import(`../engine_bridge.js`),[])]);if(F)return;if(le=m,ue=_,j&&(j.textContent=`${p.vertexCount.toLocaleString()} verts · ${c?p.surfaceFaceCount.toLocaleString()+` tris`:p.tetCount.toLocaleString()+` tets`}`),f.textContent=`Compiling WGSL compute & render pipelines…`,H.pushErrorScope(`validation`),B=await _.create(H,p,m),F){B.destroy(),B=null,await H.popErrorScope();return}if(V=await Ve.create(u,B,e.format),F){V.destroy(),V=null,B.destroy(),B=null,await H.popErrorScope();return}Ye(),V.render(G,ye,be,_e);let y=await H.popErrorScope();if(F||Z)return;if(y){console.error(`[NeDO WebGPU Validation Error]`,y.message),Q(`WebGPU shader/pipeline error: ${y.message}`);return}if(I=!0,d.classList.add(`is-hidden`),window.setTimeout(()=>{F||(d.hidden=!0)},240),g.disabled=!1,v.disabled=!1,ze(a.defaultMode),Be(B.params.iterations),He(B.params.damping),Ue(h.youngModulus),We(k),Je(),o&&k!==s){let e=k;k=s,Ke(e)}else bt()}catch(e){if(F)return;console.error(`[NeDO WebGPU Init Error]`,e),Q(e instanceof Error?e.message:`Failed to initialize WebGPU simulation.`)}finally{ae=!1}}},Qe=(e,t)=>{if(!B||!V||Ie||U)return;Ie=!0;let n=B,r=(async()=>{try{let r=u.getBoundingClientRect(),i=(e-r.left)/r.width*2-1,s=1-(t-r.top)/r.height*2,l=r.width/Math.max(r.height,1),d=Re(G,l,i,s),f=await n.readPositions();if(Y!==`pull`||F||U||B!==n||!V)return;let p=B.mesh.surfaceIds,m=a.pickRadius*a.pickRadius,h=-1,g=1/0,_=1.5;for(let e=0;e<p.length;e++){let t=p[e],n=f[t*3],r=f[t*3+1],i=f[t*3+2],a=n-d.origin[0],o=r-d.origin[1],s=i-d.origin[2],c=a*d.dir[0]+o*d.dir[1]+s*d.dir[2];if(c<=.1)continue;let l=a-c*d.dir[0],u=o-c*d.dir[1],v=s-c*d.dir[2],y=l*l+u*u+v*v;if(y>m)continue;let b=y*100+c*.05;b<g&&(g=b,h=t,_=c)}if(h>=0){let n=f[h*3],r=f[h*3+1],i=f[h*3+2];Pe=_,Fe=[n,r,i],X=[n,r,i],B.grab.active=!0,B.grab.vertex=h,B.grab.stiffness=o?Math.max(12,59400/B.mesh.vertexCount):c?18:60,B.grab.radius=a.grabRadius,B.grab.target=[n,r,i],B.uploadUniforms(),(Me!==e||Ne!==t)&&$e(Me,Ne),L&&(R=!1,L=!1,bt())}else Y=`orbit`}catch(e){if(!F&&!U)throw e}finally{Ie=!1}})();me=r.finally(()=>{me===r&&(me=null)})},$e=(e,t)=>{if(!B||!B.grab.active)return;let n=u.getBoundingClientRect(),r=(e-n.left)/n.width*2-1,i=1-(t-n.top)/n.height*2,a=n.width/Math.max(n.height,1),s=Re(G,a,r,i),c,l,d;if(o&&s.dir[1]<-.18){let e=Math.max(Fe[1],y+.02),t=(e-s.origin[1])/s.dir[1],n=s.origin[0]+s.dir[0]*t,r=s.origin[2]+s.dir[2]*t,i=Math.hypot(n-Fe[0],r-Fe[2]);l=e+Math.min(.075,i*.45);let a=(l-s.origin[1])/s.dir[1];c=Math.max(-.55,Math.min(.55,s.origin[0]+s.dir[0]*a)),d=Math.max(-.55,Math.min(.55,s.origin[2]+s.dir[2]*a))}else{c=s.origin[0]+s.dir[0]*Pe,d=s.origin[2]+s.dir[2]*Pe;let e=o&&Math.abs(c)<.44&&Math.abs(d)<.44?y+.015:.02;l=Math.max(e,s.origin[1]+s.dir[1]*Pe)}X[0]=c,X[1]=l,X[2]=d,$()},et=()=>{B&&B.grab.active&&(B.grab.active=!1,B.grab.stiffness=0,B.uploadUniforms(),$())},tt=e=>{if(U||e.button!==0&&e.button!==2||ke!==null)return;ke=e.pointerId,u.setPointerCapture(e.pointerId),Me=e.clientX,Ne=e.clientY;let t=e.button===0&&(se===`pull`||e.shiftKey);Y=t?`pull`:`orbit`,u.classList.add(`is-dragging`),t&&Qe(e.clientX,e.clientY)},nt=e=>{e.preventDefault()},rt=e=>{if(e.pointerId!==ke)return;let t=e.clientX-Me,n=e.clientY-Ne;Me=e.clientX,Ne=e.clientY,Y===`pull`?$e(e.clientX,e.clientY):Y===`orbit`&&(K.azimuth-=t*.0065,K.elevation=Math.max(-.08,Math.min(1.42,K.elevation+n*.0065)),$())},it=e=>{e.pointerId===ke&&(ke=null,Y=null,u.classList.remove(`is-dragging`),u.hasPointerCapture(e.pointerId)&&u.releasePointerCapture(e.pointerId),et())},at=e=>{if(!e.ctrlKey&&!e.metaKey)return;e.preventDefault();let t=Math.exp(e.deltaY*.004);K.distance=Math.max(.75,Math.min(4.2,K.distance*t)),$()},ot=()=>{K.azimuth=W.azimuth,K.elevation=W.elevation,K.distance=W.distance,K.target=[...W.target],$()};u.addEventListener(`pointerdown`,tt),u.addEventListener(`pointermove`,rt),u.addEventListener(`pointerup`,it),u.addEventListener(`pointercancel`,it),u.addEventListener(`contextmenu`,nt),u.addEventListener(`wheel`,at,{passive:!1}),u.addEventListener(`dblclick`,ot);let st=()=>{I&&!U&&(R?lt():(L=!L,Le(),L&&Je(),yt()))},ct=()=>{I&&!U&&L&&(z=!0,yt())},lt=()=>{B&&!U&&(et(),q++,z=!1,B.reset(),Ge(),$(),Je(),R&&(R=!1,L=!1,bt()))},ut=()=>ot(),dt=()=>{K.distance=Math.max(.75,K.distance*.84),$()},ft=()=>{K.distance=Math.min(4.2,K.distance*1.19),$()};g.addEventListener(`click`,st),_.addEventListener(`click`,ct),v.addEventListener(`click`,lt),b.addEventListener(`click`,ut),S.addEventListener(`click`,dt),C.addEventListener(`click`,ft);let pt=w.map(e=>{let t=()=>ze(e.dataset.mode===`pull`?`pull`:`orbit`);return e.addEventListener(`click`,t),[e,t]}),mt=E.map(e=>{let t=()=>Be(Number(e.dataset.iters));return e.addEventListener(`click`,t),[e,t]}),ht=D.map(e=>{let t=e.dataset.damping,n=t===`off`||t===`minimal`||t===`medium`||t===`high`?t:`low`,r=()=>He(n);return e.addEventListener(`click`,r),[e,r]}),gt=ee.map(e=>{let t=e.dataset.meshRes??`3k`,n=()=>Ke(t);return e.addEventListener(`click`,n),[e,n]}),_t=O.map(e=>{let t=()=>Ue(Number(e.dataset.young));return e.addEventListener(`click`,t),[e,t]}),vt=new IntersectionObserver(e=>{oe=e.some(e=>e.isIntersecting),oe&&!I&&!ae&&Ze(),bt()},{rootMargin:`240px 0px`});vt.observe(e);function yt(){if(xe||U||!I||!B||!H)return;let e=xt().finally(()=>{pe===e&&(pe=null)});pe=e}function bt(){Le(),$(),yt()}document.addEventListener(`visibilitychange`,bt);async function xt(){if(xe||U||!I||!B||!H)return;xe=!0;let e=()=>!F&&!Z&&!U&&oe&&!document.hidden&&(!L||z||B.isMidStep),t=e=>{if(e.generation!==q)return;let t=performance.now(),n=Math.max(.5,t-Math.max(e.t0,we));we=t;let r=n/Math.max(1,e.iterationsRun);J=J===0?r:J*.8+r*.2,Ce=Math.max(1,Math.min(20,Math.round(10/Math.max(.15,J)))),e.stepsCompleted>0&&(t>=De||L)&&(Je(),De=t+100)},n=null,r=null,i=performance.now(),a=B.stepCount,o=q;try{for(;e();){let s=q;s!==o&&(i=performance.now(),a=B.stepCount,o=s);let c=4;if(!z&&!L&&!B.isMidStep){let e=B.params.timestep*1e3,o=performance.now();if(c=a+Math.floor((o-i)/e)-B.stepCount,c<=0){if(n&&r){if(await n,F||Z)return;t(r),n=null,r=null}let o=i+(B.stepCount-a+1)*e,s=Math.max(1,Math.min(12,o-performance.now()));await new Promise(e=>window.setTimeout(e,s));continue}c>24&&(i=o,a=B.stepCount,c=4)}let u=performance.now(),d=Number.isFinite(l)?Math.round(l/B.params.timestep):1/0,f=Math.max(1,d-B.stepCount),p=z||L||B.needsPerStepUniform?1:Math.min(B.grab.active?2:4,c,f),m=p===1?Math.min(Ce,B.remainingIterations):Ce;if(B.grab.active&&!B.isMidStep){let e=B.grab.target,t=X[0]-e[0],n=X[1]-e[1],r=X[2]-e[2],i=Math.hypot(t,n,r);if(i>1e-6){let a=Math.max(1,Math.round(B.params.iterations)),o=2*Math.min(p,Math.max(1,Math.floor(m/a)))*B.params.timestep,s=Math.min(1,o/i);B.setGrabTarget(e[0]+t*s,e[1]+n*s,e[2]+r*s)}}let h=Number.isFinite(d)&&B.stepCount+p>=d,g=u>=Te||L||z||h;Se||H.pushErrorScope(`validation`);let{stepsCompleted:_,iterationsRun:v}=B.advanceSteps(m,p,g);if(_>0&&(g&&(Te=u+250),z=!1,Number.isFinite(d)&&B.stepCount>=d&&(L=!0,R=!0,Le()),$()),!Se){Se=!0;let e=await H.popErrorScope();if(e)throw Error(e.message)}let y=H.queue.onSubmittedWorkDone(),b={generation:s,t0:u,iterationsRun:v,stepsCompleted:_};if(n&&r){if(await n,F||Z)return;t(r)}if(n=y,r=b,!e()){if(await n,F||Z)return;t(r),n=null,r=null}}n&&r&&(await n,!F&&!Z&&t(r))}catch(e){F||Q(`WebGPU runtime error: ${e instanceof Error?e.message:e}`)}finally{xe=!1}}function $(){Oe||!I||U||F||Z||!oe||document.hidden||(Oe=window.requestAnimationFrame(St))}function St(e){if(Oe=0,!V||!B||U||F||Z||!oe||document.hidden)return;let t=he>0?Math.min(.05,Math.max(.001,(e-he)*.001)):1/60;he=e;let n=1-Math.exp(-15*t),r=K.azimuth-G.azimuth,i=K.elevation-G.elevation,a=K.distance-G.distance,o=K.target[0]-G.target[0],s=K.target[1]-G.target[1],c=K.target[2]-G.target[2];Math.abs(r)>1e-4||Math.abs(i)>1e-4||Math.abs(a)>1e-4||Math.abs(o)>1e-4||Math.abs(s)>1e-4||Math.abs(c)>1e-4?(G.azimuth+=r*n,G.elevation+=i*n,G.distance+=a*n,G.target[0]+=o*n,G.target[1]+=s*n,G.target[2]+=c*n,$()):he=0,V.render(G,ye,be,_e)}return()=>{F=!0,window.cancelAnimationFrame(Oe),vt.disconnect(),Xe.disconnect(),ge.removeEventListener(`change`,ve),document.removeEventListener(`visibilitychange`,bt),u.removeEventListener(`pointerdown`,tt),u.removeEventListener(`pointermove`,rt),u.removeEventListener(`pointerup`,it),u.removeEventListener(`pointercancel`,it),u.removeEventListener(`contextmenu`,nt),u.removeEventListener(`wheel`,at),u.removeEventListener(`dblclick`,ot),g.removeEventListener(`click`,st),_.removeEventListener(`click`,ct),v.removeEventListener(`click`,lt),b.removeEventListener(`click`,ut),S.removeEventListener(`click`,dt),C.removeEventListener(`click`,ft);for(let[e,t]of pt)e.removeEventListener(`click`,t);for(let[e,t]of mt)e.removeEventListener(`click`,t);for(let[e,t]of ht)e.removeEventListener(`click`,t);for(let[e,t]of gt)e.removeEventListener(`click`,t);for(let[e,t]of _t)e.removeEventListener(`click`,t);V?.destroy(),B?.destroy()}}if(typeof document<`u`)for(let e of document.querySelectorAll(`[data-simulation-examples]`)){let t=[...e.querySelectorAll(`[role=tab]`)],n=[...e.querySelectorAll(`[role=tabpanel]`)],r=n.map(e=>{let t=e.querySelector(`figure`);return t.remove(),t}),i=-1,a;function o(e){if(e===i)return;a?.(),i>=0&&n[i].replaceChildren(),i=e,t.forEach((e,t)=>{e.setAttribute(`aria-selected`,String(t===i)),e.tabIndex=t===i?0:-1,n[t].hidden=t!==i});let o=t[i],s=o.parentElement;if(s.scrollWidth>s.clientWidth){let e=s.getBoundingClientRect(),t=o.getBoundingClientRect();s.scrollLeft+=Math.min(0,t.left-e.left)+Math.max(0,t.right-e.right)}let c=n[i];c.append(r[i].cloneNode(!0));let l=c.querySelector(`[data-nedo-demo]`);a=Je({root:l,meshUrl:l.dataset.meshUrl,weightsUrl:l.dataset.weightsUrl,halfWeightsUrl:l.dataset.halfWeightsUrl})}let s=()=>{let e=location.hash.slice(1);return e?t.findIndex(t=>t.id===e||(t.dataset.legacyIds?.split(`,`).includes(e)??!1)):-1};o(Math.max(0,s())),t.forEach((e,n)=>{e.addEventListener(`click`,()=>{o(n),history.replaceState(history.state,``,`#`+e.id)}),e.addEventListener(`keydown`,e=>{let r;switch(e.key){case`ArrowRight`:r=(n+1)%t.length;break;case`ArrowLeft`:r=(n+t.length-1)%t.length;break;case`Home`:r=0;break;case`End`:r=t.length-1;break;default:return}e.preventDefault(),t[r].focus()})});let c=()=>e.hasAttribute(`data-fullscreen`);function l(t){if(t===c())return;e.toggleAttribute(`data-fullscreen`,t),document.documentElement.classList.toggle(`nedo-demo-fullscreen`,t);let n=new URL(location.href);n.searchParams.delete(`fullscreen`);let r=n.searchParams.toString();n.search=t?`?fullscreen`+(r?`&`+r:``):r,history.replaceState(history.state,``,n),t?e.requestFullscreen?.().catch(()=>{}):(document.fullscreenElement===e&&document.exitFullscreen().catch(()=>{}),e.scrollIntoView({block:`nearest`}))}e.addEventListener(`click`,e=>{e.target.closest(`[data-action='fullscreen']`)&&l(!c())});let u=!1;document.addEventListener(`fullscreenchange`,()=>{let t=document.fullscreenElement===e;u&&!t&&l(!1),u=t}),window.addEventListener(`keydown`,e=>{e.key===`Escape`&&c()&&!document.fullscreenElement&&l(!1)}),window.addEventListener(`hashchange`,()=>{let e=s();e>=0&&o(e)}),window.addEventListener(`pagehide`,()=>{a?.(),a=void 0,i>=0&&n[i].replaceChildren(),i=-1}),window.addEventListener(`pageshow`,e=>{e.persisted&&o(Math.max(0,s()))})}export{m as a,h as c,t as d,p as i,a as l,ie as n,f as o,D as r,b as s,Oe as t,i as u,O as buildBallMesh,A as buildClothMesh,j as loadManipulationAsset,s as loadMeshAsset,c as loadWeightsAsset,Je as mountNedoDemo};