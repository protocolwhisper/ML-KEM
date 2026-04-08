#include <metal_stdlib>
using namespace metal;

constant int MLKEM_Q = 3329;

inline int mod_q(int value) {
    int reduced = value % MLKEM_Q;
    return reduced < 0 ? reduced + MLKEM_Q : reduced;
}

inline int mul_mod_q(int lhs, int rhs) {
    return mod_q(lhs * rhs);
}

kernel void ntt_stage(
    device int *coeffs [[buffer(0)]],
    constant int &length [[buffer(1)]],
    constant int &stageBase [[buffer(2)]],
    constant int &polyCount [[buffer(3)]],
    constant int *zetas [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint butterfliesPerPoly = 128;
    if (gid >= butterfliesPerPoly * uint(polyCount)) {
        return;
    }

    uint polyIndex = gid / butterfliesPerPoly;
    uint butterflyIndex = gid % butterfliesPerPoly;
    uint block = butterflyIndex / uint(length);
    uint offset = butterflyIndex % uint(length);
    uint start = block * uint(length * 2);
    uint j = (polyIndex * 256u) + start + offset;

    int zeta = zetas[stageBase + int(block)];
    int top = coeffs[j];
    int bottom = coeffs[j + uint(length)];
    int t = mul_mod_q(zeta, bottom);

    coeffs[j] = mod_q(top + t);
    coeffs[j + uint(length)] = mod_q(top - t);
}

kernel void intt_stage(
    device int *coeffs [[buffer(0)]],
    constant int &length [[buffer(1)]],
    constant int &stageBase [[buffer(2)]],
    constant int &polyCount [[buffer(3)]],
    constant int *zetas [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint butterfliesPerPoly = 128;
    if (gid >= butterfliesPerPoly * uint(polyCount)) {
        return;
    }

    uint polyIndex = gid / butterfliesPerPoly;
    uint butterflyIndex = gid % butterfliesPerPoly;
    uint block = butterflyIndex / uint(length);
    uint offset = butterflyIndex % uint(length);
    uint start = block * uint(length * 2);
    uint j = (polyIndex * 256u) + start + offset;

    int zeta = zetas[stageBase - int(block)];
    int t = coeffs[j];
    int u = coeffs[j + uint(length)];

    coeffs[j] = mod_q(t + u);
    coeffs[j + uint(length)] = mul_mod_q(zeta, mod_q(u - t));
}

kernel void scale_polynomials(
    device int *coeffs [[buffer(0)]],
    constant int &factor [[buffer(1)]],
    constant int &valueCount [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= uint(valueCount)) {
        return;
    }

    coeffs[gid] = mul_mod_q(coeffs[gid], factor);
}

kernel void pointwise_accumulate(
    const device int *lhs [[buffer(0)]],
    const device int *rhs [[buffer(1)]],
    device int *out [[buffer(2)]],
    constant int &termCount [[buffer(3)]],
    constant int *gammas [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= 128u) {
        return;
    }

    uint offset = gid * 2u;
    int gamma = gammas[gid];
    int accum0 = 0;
    int accum1 = 0;

    for (int term = 0; term < termCount; ++term) {
        uint base = uint(term) * 256u + offset;
        int a0 = lhs[base];
        int a1 = lhs[base + 1u];
        int b0 = rhs[base];
        int b1 = rhs[base + 1u];

        int c0 = mod_q(mul_mod_q(a0, b0) + mul_mod_q(gamma, mul_mod_q(a1, b1)));
        int c1 = mod_q(mul_mod_q(a0, b1) + mul_mod_q(a1, b0));

        accum0 = mod_q(accum0 + c0);
        accum1 = mod_q(accum1 + c1);
    }

    out[offset] = accum0;
    out[offset + 1u] = accum1;
}
