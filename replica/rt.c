// Monte Carlo shoot-and-bounce on a heightmap mesh, written to follow Sionna RT 1.1.0's
// RadioMapSolver with a mesh measurement surface (radio_map_solver.py, radio_material.py,
// mesh_radio_map.py, utils/jones.py, utils/electromagnetics.py). Our own code, for studying how
// the challenge labels were made. It is not used by the submission.
//
// What one ray does, as in Sionna:
//   * starts at the TX along a Fibonacci-lattice direction, field = theta_hat (V-pol, iso, gain 1),
//     ray-tube solid angle 4 pi / N
//   * every crossing of the measurement surface (terrain + 1 m, transparent) adds
//     |E|^2 * solid_angle / (|cos| * triangle area) to that triangle; the ray goes on unchanged
//   * every terrain hit samples ONE event with probabilities proportional to
//     |R|^2 (1-S^2) specular, |R|^2 S^2 diffuse, |T|^2 refraction (|R|^2 = |r_te|^2 + |r_tm|^2),
//     and scales the field by 1/sqrt(probability):
//       specular   J = R_O diag(r_te, r_tm) R_I,   times sqrt(1-S^2)
//       refraction J = R_O diag(t_te, t_tm) R_I,   straight through, times 1
//       diffuse    J = sqrt(fs * solid_angle) * gamma * XPD, times S; new direction uniform on the
//                  hemisphere, fs = cos(theta_o)/pi, gamma = |J_spec E| / |E|; solid angle -> 2 pi
//   * up to max_depth terrain interactions; no Russian roulette; leaves when it hits nothing
// Coefficients: ITU-R P.2040 single-layer slab (thickness d), as itu_coefficients_single_layer_slab.
//
// Build: cc -O3 -shared -fPIC -o librt.so rt.c   (macOS threads via GCD, Linux via OpenMP -fopenmp)

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <omp.h>
#endif

typedef double complex cplx;

typedef struct {
    int H, W;              // vertices per side
    double s;              // vertex spacing, m
    const float *z;        // H*W terrain heights; vertex (i, j) is at x = j*s, y = i*s
    int diag;              // 0: each quad split along v00-v11, 1: along v01-v10
    double meas_dz;        // measurement surface height above the terrain (1 m)
    double tx[3];          // TX position, m
    double lambda;         // wavelength, m
    double eta_re, eta_im; // complex relative permittivity eta_r - j sigma/(omega eps0): pass eta_im < 0
    double thick;          // slab thickness, m
    double S;              // scattering coefficient
    double kx;             // XPD coefficient
    int max_depth;
    int spec_on, diff_on, refr_on;
    uint64_t n_lattice;    // number of lattice directions (Sionna's samples_per_tx)
    uint64_t r0, r1;       // trace lattice rays [r0, r1)
    uint64_t seed;
    int nthreads;
    // spawn offset after a surface hit, along the normal toward the outgoing side:
    // off_abs + off_rel * (1 + max(|x + fx|, |y + fy|, |z + fz|)), as Mitsuba's offset_p with
    // off_rel = RayEpsilon (1500 * 2^-24); (fx, fy, fz) moves the origin to Sionna's scene frame
    double off_abs, off_rel, fx, fy, fz;
} params_t;

#define NCAT 8             // bitmask of events seen so far: 1 specular, 2 diffuse, 4 refraction

// ---------------------------------------------------------------- small vector helpers
typedef struct { double x, y, z; } v3;
static inline v3 v(double x, double y, double z) { v3 r = {x, y, z}; return r; }
static inline v3 add(v3 a, v3 b) { return v(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3 sub(v3 a, v3 b) { return v(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline v3 mul(v3 a, double k) { return v(a.x * k, a.y * k, a.z * k); }
static inline double dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline v3 cross(v3 a, v3 b) { return v(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline double norm(v3 a) { return sqrt(dot(a, a)); }
static inline v3 normalize(v3 a) { double n = norm(a); return n > 0 ? mul(a, 1.0 / n) : a; }

// theta_hat of a propagation direction (Sionna's implicit Jones basis vector); phi_hat = k x theta_hat
static inline v3 theta_hat(v3 k) {
    double th = acos(fmax(-1.0, fmin(1.0, k.z)));
    double ph = atan2(k.y, k.x);
    return v(cos(th) * cos(ph), cos(th) * sin(ph), -sin(th));
}

// ---------------------------------------------------------------- random numbers (counter based)
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static inline double u01(uint64_t seed, uint64_t ray, uint64_t k) {
    uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL ^ mix64(ray * 0xd1b54a32d192ed03ULL + k));
    return (h >> 11) * (1.0 / 9007199254740992.0);
}

// ---------------------------------------------------------------- mesh
typedef struct {
    const params_t *p;
    double zmax, zmin;
    float *cmax, *cmin;    // per-cell max of (terrain + meas_dz) and min of terrain
} mesh_t;

// the three vertices of triangle k (0/1) of cell (i, j); surface 0 terrain, 1 measurement
static inline void tri_verts(const mesh_t *m, int i, int j, int k, int surf, v3 *a, v3 *b, v3 *c) {
    const params_t *p = m->p;
    int W = p->W;
    double dz = surf ? p->meas_dz : 0.0, s = p->s;
#define VTX(ii, jj) v((jj) * s, (ii) * s, p->z[(ii) * W + (jj)] + dz)
    if (p->diag == 0) {
        if (k == 0) { *a = VTX(i, j); *b = VTX(i, j + 1); *c = VTX(i + 1, j + 1); }
        else        { *a = VTX(i, j); *b = VTX(i + 1, j); *c = VTX(i + 1, j + 1); }
    } else {
        if (k == 0) { *a = VTX(i, j); *b = VTX(i, j + 1); *c = VTX(i + 1, j); }
        else        { *a = VTX(i, j + 1); *b = VTX(i + 1, j + 1); *c = VTX(i + 1, j); }
    }
#undef VTX
}

static inline int mt_hit(v3 o, v3 d, v3 p0, v3 p1, v3 p2, double tmin, double tmax, double *t_out) {
    const double eps = 1e-9;
    v3 e1 = sub(p1, p0), e2 = sub(p2, p0);
    v3 pv = cross(d, e2);
    double det = dot(e1, pv);
    if (fabs(det) < 1e-14) return 0;
    double inv = 1.0 / det;
    v3 tv = sub(o, p0);
    double u = dot(tv, pv) * inv;
    if (u < -eps || u > 1 + eps) return 0;
    v3 qv = cross(tv, e1);
    double w = dot(d, qv) * inv;
    if (w < -eps || u + w > 1 + eps) return 0;
    double t = dot(e2, qv) * inv;
    if (t <= tmin || t >= tmax) return 0;
    *t_out = t;
    return 1;
}

// Nearest hit along o + t d, t in (tmin, tmax). surfaces: bit0 terrain, bit1 measurement.
// Returns 0 (no hit), 1 terrain, 2 measurement; sets t and triangle index.
static int trace(const mesh_t *m, v3 o, v3 d, double tmin, double tmax, int surfaces, double *t_hit, int *tri) {
    const params_t *p = m->p;
    int H = p->H, W = p->W;
    double s = p->s, X = (W - 1) * s, Y = (H - 1) * s;
    // clip to the mesh footprint
    double t0 = tmin, t1 = tmax;
    double ox = o.x, oy = o.y;
    if (fabs(d.x) < 1e-15) { if (ox < 0 || ox > X) return 0; }
    else { double a = (0 - ox) / d.x, b = (X - ox) / d.x; if (a > b) { double q = a; a = b; b = q; }
           t0 = fmax(t0, a); t1 = fmin(t1, b); }
    if (fabs(d.y) < 1e-15) { if (oy < 0 || oy > Y) return 0; }
    else { double a = (0 - oy) / d.y, b = (Y - oy) / d.y; if (a > b) { double q = a; a = b; b = q; }
           t0 = fmax(t0, a); t1 = fmin(t1, b); }
    // clip to the height band where anything can be hit
    double ztop = m->zmax + p->meas_dz;
    if (fabs(d.z) < 1e-15) { if (o.z > ztop || o.z < m->zmin) return 0; }
    else { double a = (m->zmin - o.z) / d.z, b = (ztop - o.z) / d.z; if (a > b) { double q = a; a = b; b = q; }
           t0 = fmax(t0, a); t1 = fmin(t1, b); }
    if (t0 >= t1) return 0;
    // 2D DDA over cells
    double tc = t0;
    double px = ox + d.x * tc, py = oy + d.y * tc;
    int j = (int)floor(px / s), i = (int)floor(py / s);
    if (j < 0) j = 0; if (j > W - 2) j = W - 2;
    if (i < 0) i = 0; if (i > H - 2) i = H - 2;
    int sj = d.x > 0 ? 1 : -1, si = d.y > 0 ? 1 : -1;
    double tdx = fabs(d.x) > 1e-15 ? s / fabs(d.x) : INFINITY;
    double tdy = fabs(d.y) > 1e-15 ? s / fabs(d.y) : INFINITY;
    double tnx = fabs(d.x) > 1e-15 ? ((d.x > 0 ? (j + 1) * s : j * s) - ox) / d.x : INFINITY;
    double tny = fabs(d.y) > 1e-15 ? ((d.y > 0 ? (i + 1) * s : i * s) - oy) / d.y : INFINITY;
    for (;;) {
        double te = fmin(fmin(tnx, tny), t1);
        // skip the cell if the ray is above or below everything in it over [tc, te]
        double za = o.z + d.z * tc, zb = o.z + d.z * te;
        double zlo = fmin(za, zb), zhi = fmax(za, zb);
        int cell = i * (W - 1) + j;
        if (!(zlo > m->cmax[cell] || zhi < m->cmin[cell])) {
            double best = INFINITY; int bk = -1, bs = 0;
            for (int surf = 0; surf < 2; surf++) {
                if (!(surfaces & (1 << surf))) continue;
                for (int k = 0; k < 2; k++) {
                    v3 a, b, c; double t;
                    tri_verts(m, i, j, k, surf, &a, &b, &c);
                    if (mt_hit(o, d, a, b, c, tmin, tmax, &t) && t < best) { best = t; bk = k; bs = surf; }
                }
            }
            if (bk >= 0) { *t_hit = best; *tri = 2 * cell + bk; return bs ? 2 : 1; }
        }
        if (te >= t1) return 0;
        tc = te;
        if (tnx < tny) { j += sj; tnx += tdx; if (j < 0 || j > W - 2) return 0; }
        else           { i += si; tny += tdy; if (i < 0 || i > H - 2) return 0; }
    }
}

static inline v3 tri_normal(const mesh_t *m, int tri, double *area) {
    int cell = tri >> 1, k = tri & 1, Wc = m->p->W - 1;
    v3 a, b, c;
    tri_verts(m, cell / Wc, cell % Wc, k, 0, &a, &b, &c);
    v3 n = cross(sub(b, a), sub(c, a));
    double l = norm(n);
    if (area) *area = 0.5 * l;
    return mul(n, 1.0 / l);
}

// ---------------------------------------------------------------- slab coefficients
static void slab(const params_t *p, double cos_t, cplx *r_te, cplx *r_tm, cplx *t_te, cplx *t_tm) {
    cplx eta = p->eta_re + I * p->eta_im;
    double sin2 = 1.0 - cos_t * cos_t;
    cplx a = csqrt(eta - sin2);
    cplx q = 2.0 * M_PI * p->thick / p->lambda * a;
    cplx rte = (cos_t - a) / (cos_t + a);
    cplx rtm = (eta * cos_t - a) / (eta * cos_t + a);
    cplx e1 = cexp(-I * q), e2 = cexp(-2.0 * I * q);
    cplx dte = 1.0 - rte * rte * e2, dtm = 1.0 - rtm * rtm * e2;
    *r_te = rte * (1.0 - e2) / dte;
    *r_tm = rtm * (1.0 - e2) / dtm;
    *t_te = (1.0 - rte * rte) * e1 / dte;
    *t_tm = (1.0 - rtm * rtm) * e1 / dtm;
}

// Jones matrix of a specular reflection or refraction, acting on (E_theta, E_phi) of k_in and
// giving (E_theta, E_phi) of k_out, as jones_matrix_to_world_implicit.
static void apply_fresnel(v3 k_in, v3 k_out, v3 s_te, cplx c1, cplx c2, cplx *ea, cplx *eb) {
    v3 thi = theta_hat(k_in);
    double c = dot(thi, s_te), sn = dot(k_in, cross(thi, s_te));
    cplx as = c * (*ea) + sn * (*eb), ap = -sn * (*ea) + c * (*eb);
    as *= c1; ap *= c2;
    v3 tho = theta_hat(k_out);
    c = dot(s_te, tho); sn = dot(k_out, cross(s_te, tho));
    *ea = c * as + sn * ap;
    *eb = -sn * as + c * ap;
}

static inline double spawn_off(const params_t *p, v3 h) {
    double m = fmax(fabs(h.x + p->fx), fmax(fabs(h.y + p->fy), fabs(h.z + p->fz)));
    return p->off_abs + p->off_rel * (1.0 + m);
}

// ---------------------------------------------------------------- one batch of rays
typedef struct {
    const mesh_t *m;
    double *acc;           // NCAT * ntri
    uint32_t *hits;        // ntri
    double *tri_area;      // ntri (3D)
    v3 *tri_n;             // ntri, measurement-surface normals
} worker_t;

static void trace_ray(const worker_t *w, uint64_t r) {
    const mesh_t *m = w->m;
    const params_t *p = m->p;
    int ntri = 2 * (p->H - 1) * (p->W - 1);
    // Fibonacci lattice direction, cast to float as Sionna's Point2f
    const double golden = (1.0 + sqrt(5.0)) / 2.0;
    double fx = (double)r / golden; fx -= floor(fx);
    double fy = (double)r / (double)(p->n_lattice - 1);
    float sx = (float)fx, sy = (float)fy;
    double zz = 1.0 - 2.0 * (double)sy;
    double rr = sqrt(fmax(0.0, 1.0 - zz * zz)), ph = 2.0 * M_PI * (double)sx;
    v3 d = v(rr * cos(ph), rr * sin(ph), zz);
    v3 o = v(p->tx[0], p->tx[1], p->tx[2]);
    cplx ea = 1.0, eb = 0.0;                     // V-pol: all in theta_hat
    double omega = 4.0 * M_PI / (double)p->n_lattice;
    int depth = 0, cat = 0;
    uint64_t draw = 0;
    for (int guard = 0; guard < 100000; guard++) {
        double t; int tri;
        int what = trace(m, o, d, 0.0, INFINITY, 3, &t, &tri);
        if (!what) return;
        v3 h = add(o, mul(d, t));
        if (what == 2) {                         // measurement surface: record and go on
            double c = fabs(dot(w->tri_n[tri], d));
            double pw = creal(ea * conj(ea)) + creal(eb * conj(eb));
            if (c > 0) {
                w->acc[(size_t)cat * ntri + tri] += pw * omega / (c * w->tri_area[tri]);
                w->hits[tri]++;
            }
            v3 n = w->tri_n[tri];
            double off = spawn_off(p, h);
            o = add(h, mul(n, dot(n, d) > 0 ? off : -off));
            continue;
        }
        // terrain interaction
        double area;
        v3 n = tri_normal(m, tri, &area);
        if (dot(n, d) > 0) n = mul(n, -1.0);     // face the incoming wave
        double cos_i = -dot(d, n);
        cplx rte, rtm, tte, ttm;
        slab(p, cos_i, &rte, &rtm, &tte, &ttm);
        double R = creal(rte * conj(rte)) + creal(rtm * conj(rtm));
        double T = creal(tte * conj(tte)) + creal(ttm * conj(ttm));
        double S2 = p->S * p->S;
        double prs = p->spec_on ? R * (1 - S2) : 0, prd = p->diff_on ? R * S2 : 0, pt = p->refr_on ? T : 0;
        double sum = prs + prd + pt;
        if (sum <= 0) return;
        prs /= sum; prd /= sum; pt /= sum;
        double u = u01(p->seed, r, draw++);
        v3 s_te = cross(d, n);
        if (norm(s_te) < 1e-12) { s_te = fabs(n.x) < 0.9 ? cross(n, v(1, 0, 0)) : cross(n, v(0, 1, 0)); }
        s_te = normalize(s_te);
        v3 k_spec = sub(d, mul(n, 2.0 * dot(d, n)));
        if (u < prd) {                           // diffuse
            cplx ga = ea, gb = eb;
            apply_fresnel(d, k_spec, s_te, rte, rtm, &ga, &gb);
            double ein = sqrt(creal(ea * conj(ea)) + creal(eb * conj(eb)));
            double eout = sqrt(creal(ga * conj(ga)) + creal(gb * conj(gb)));
            double gamma = ein > 0 ? eout / ein : 0;
            // uniform direction on the hemisphere around n
            double u1 = u01(p->seed, r, draw++), u2 = u01(p->seed, r, draw++);
            double cz = u1, sz = sqrt(fmax(0.0, 1 - cz * cz)), pp = 2 * M_PI * u2;
            v3 t1 = normalize(fabs(n.x) < 0.9 ? cross(n, v(1, 0, 0)) : cross(n, v(0, 1, 0)));
            v3 t2 = cross(n, t1);
            v3 ko = add(add(mul(t1, sz * cos(pp)), mul(t2, sz * sin(pp))), mul(n, cz));
            double fs = cz / M_PI;
            double a = sqrt(1 - p->kx), b = sqrt(p->kx);
            cplx na = a * ea - b * eb, nb = b * ea + a * eb;
            double scale = sqrt(fs * omega) * gamma * p->S / sqrt(prd);
            ea = na * scale; eb = nb * scale;
            omega = 2.0 * M_PI;
            d = ko; cat |= 2;
        } else if (u < prd + prs) {              // specular
            apply_fresnel(d, k_spec, s_te, rte, rtm, &ea, &eb);
            double scale = sqrt(1 - S2) / sqrt(prs);
            ea *= scale; eb *= scale;
            d = k_spec; cat |= 1;
        } else {                                 // refraction: straight through
            apply_fresnel(d, d, s_te, tte, ttm, &ea, &eb);
            double scale = 1.0 / sqrt(pt);
            ea *= scale; eb *= scale;
            cat |= 4;
        }
        depth++;
        if (depth > p->max_depth) return;
        double off = spawn_off(p, h);
        o = add(h, mul(n, dot(n, d) > 0 ? off : -off));
    }
}

// ---------------------------------------------------------------- entry points
static void build_mesh(const params_t *p, mesh_t *m) {
    int H = p->H, W = p->W;
    m->p = p;
    m->zmax = -INFINITY; m->zmin = INFINITY;
    for (int k = 0; k < H * W; k++) { m->zmax = fmax(m->zmax, p->z[k]); m->zmin = fmin(m->zmin, p->z[k]); }
    m->cmax = malloc(sizeof(float) * (H - 1) * (W - 1));
    m->cmin = malloc(sizeof(float) * (H - 1) * (W - 1));
    for (int i = 0; i < H - 1; i++)
        for (int j = 0; j < W - 1; j++) {
            float a = p->z[i * W + j], b = p->z[i * W + j + 1], c = p->z[(i + 1) * W + j], d = p->z[(i + 1) * W + j + 1];
            float hi = fmaxf(fmaxf(a, b), fmaxf(c, d)), lo = fminf(fminf(a, b), fminf(c, d));
            m->cmax[i * (W - 1) + j] = hi + (float)p->meas_dz + 1e-4f;
            m->cmin[i * (W - 1) + j] = lo - 1e-4f;
        }
}

// Traces rays [r0, r1). acc (NCAT * ntri doubles) and hits (ntri) are added to, not cleared.
// acc holds sum of |E|^2 * solid_angle / (|cos| * area); multiply by (lambda / 4 pi)^2 for path gain.
int rt_trace(const params_t *p, double *acc, uint32_t *hits) {
    mesh_t m; build_mesh(p, &m);
    int ntri = 2 * (p->H - 1) * (p->W - 1);
    double *area = malloc(sizeof(double) * ntri);
    v3 *nrm = malloc(sizeof(v3) * ntri);
    for (int t = 0; t < ntri; t++) nrm[t] = tri_normal(&m, t, &area[t]);
    int nt = p->nthreads > 0 ? p->nthreads : 1;
    double **accs = malloc(sizeof(double *) * nt);
    uint32_t **hs = malloc(sizeof(uint32_t *) * nt);
    for (int k = 0; k < nt; k++) {
        accs[k] = calloc((size_t)NCAT * ntri, sizeof(double));
        hs[k] = calloc(ntri, sizeof(uint32_t));
    }
    uint64_t total = p->r1 - p->r0, block = 4096;
    uint64_t nblocks = (total + block - 1) / block;
#ifdef __APPLE__
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
#else
    #pragma omp parallel for num_threads(nt) schedule(static, 1)
    for (int k = 0; k < nt; k++) {
#endif
        worker_t w = {&m, accs[k], hs[k], area, nrm};
        for (uint64_t b = k; b < nblocks; b += nt) {
            uint64_t a0 = p->r0 + b * block, a1 = a0 + block;
            if (a1 > p->r1) a1 = p->r1;
            for (uint64_t r = a0; r < a1; r++) trace_ray(&w, r);
        }
#ifdef __APPLE__
    });
#else
    }
#endif
    for (int k = 0; k < nt; k++) {
        for (size_t q = 0; q < (size_t)NCAT * ntri; q++) acc[q] += accs[k][q];
        for (int q = 0; q < ntri; q++) hits[q] += hs[k][q];
        free(accs[k]); free(hs[k]);
    }
    free(accs); free(hs); free(area); free(nrm); free(m.cmax); free(m.cmin);
    return 0;
}

// Expected line-of-sight term per measurement triangle: mean over q*q sub-triangle points of
// vis(TX -> point) / r^2 (the limit of the lattice estimate as N -> infinity), in 1/m^2.
int rt_los(const params_t *p, int q, double *out) {
    mesh_t m; build_mesh(p, &m);
    int ntri = 2 * (p->H - 1) * (p->W - 1), Wc = p->W - 1;
    v3 tx = v(p->tx[0], p->tx[1], p->tx[2]);
    int nt = p->nthreads > 0 ? p->nthreads : 1;
#ifdef __APPLE__
    dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
#else
    #pragma omp parallel for num_threads(nt) schedule(static, 1)
    for (int k = 0; k < nt; k++) {
#endif
        for (int t = k; t < ntri; t += nt) {
            int cell = t >> 1;
            v3 a, b, c;
            tri_verts(&m, cell / Wc, cell % Wc, t & 1, 1, &a, &b, &c);
            double sum = 0; int cnt = 0;
            for (int u = 0; u < q; u++)
                for (int w = 0; w < q - u; w++) {
                    for (int up = 0; up < 2; up++) {   // the q^2 sub-triangles: upright and inverted
                        double bu, bw;
                        if (!up) { bu = (u + 1.0 / 3) / q; bw = (w + 1.0 / 3) / q; }
                        else { if (u + w > q - 2) continue; bu = (u + 2.0 / 3) / q; bw = (w + 2.0 / 3) / q; }
                        v3 pt = add(a, add(mul(sub(b, a), bu), mul(sub(c, a), bw)));
                        v3 dd = sub(pt, tx);
                        double L = norm(dd);
                        v3 dn = mul(dd, 1.0 / L);
                        double th; int tr;
                        int hit = trace(&m, tx, dn, 0.0, L * (1 - 1e-9), 1, &th, &tr);
                        if (!hit) sum += 1.0 / (L * L);
                        cnt++;
                    }
                }
            out[t] = sum / cnt;
        }
#ifdef __APPLE__
    });
#else
    }
#endif
    free(m.cmax); free(m.cmin);
    return 0;
}
