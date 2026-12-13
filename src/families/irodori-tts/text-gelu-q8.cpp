#include "text-gelu-q8.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "ggml-cpu.h"

#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__)
#include <dlfcn.h>
#include <immintrin.h>
#include <link.h>
#endif

namespace irodori {

#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__)
namespace {

constexpr int block_size = 32;
constexpr float sqrt_half = .70710678118654752440f;
// Margin over the largest observed difference (2^-22) in the exhaustive
// scalar vs. AVX-512 erff comparison on evox1 for |argument| <= 8.
constexpr float erf_error = 0x1p-20f;

using Erf16 = __m512 (*)(__m512);

struct Q8Block {
    ggml_fp16_t scale;
    int8_t values[block_size];
};
static_assert(sizeof(Q8Block) == 34);

using BuildId = std::array<uint8_t, 20>;

bool elf_matches(const void * function, uintptr_t offset, const BuildId & id) {
    Dl_info info{};
    if (!function || !dladdr(function, &info) ||
            reinterpret_cast<uintptr_t>(function) - reinterpret_cast<uintptr_t>(info.dli_fbase) != offset) {
        return false;
    }
    struct Match {
        uintptr_t base;
        const BuildId & id;
    } match{reinterpret_cast<uintptr_t>(info.dli_fbase), id};

    return dl_iterate_phdr([](dl_phdr_info * object, size_t, void * arg) {
        const auto & expected = *static_cast<Match *>(arg);
        if (object->dlpi_addr != expected.base) {
            return 0;
        }
        const auto align4 = [](size_t bytes) { return (bytes + 3) & ~size_t{3}; };
        for (int i = 0; i < object->dlpi_phnum; ++i) {
            const auto & section = object->dlpi_phdr[i];
            if (section.p_type != PT_NOTE) {
                continue;
            }
            auto * data = reinterpret_cast<const char *>(object->dlpi_addr + section.p_vaddr);
            size_t remaining = section.p_filesz;
            while (remaining >= sizeof(ElfW(Nhdr))) {
                ElfW(Nhdr) note{};
                std::memcpy(&note, data, sizeof(note));
                const auto name_size = align4(note.n_namesz);
                const auto desc_size = align4(note.n_descsz);
                const auto size = sizeof(note) + name_size + desc_size;
                if (size > remaining) {
                    break;
                }
                const auto * name = data + sizeof(note);
                if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                        note.n_descsz == expected.id.size() && std::memcmp(name, "GNU", 4) == 0 &&
                        std::memcmp(name + name_size, expected.id.data(), expected.id.size()) == 0) {
                    return 1;
                }
                data += size;
                remaining -= size;
            }
        }
        return 0;
    }, &match) == 1;
}

Erf16 vector_erf() {
    static auto fn = []() -> Erf16 {
        if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512dq")) {
            return nullptr;
        }
        // The bound was measured for these two resolved implementations.
        // Other libm builds keep the ordinary ggml GELU path.
        constexpr BuildId libm = {0x9f,0x61,0xa7,0x87,0xd3,0xd0,0x88,0xa0,0x04,0x87,
                                  0xb5,0x10,0x39,0x1f,0xce,0x11,0x52,0x3e,0xdc,0x21};
        constexpr BuildId libmvec = {0x17,0x39,0xd3,0x58,0xba,0x06,0x92,0xe2,0x98,0xe2,
                                     0xbb,0x1f,0xec,0xe8,0x57,0xc0,0xe0,0x8b,0x01,0xf7};
        if (!elf_matches(reinterpret_cast<const void *>(static_cast<float (*)(float)>(&::erff)), 0x8d3e0, libm)) {
            return nullptr;
        }
        void * handle = dlopen("libmvec.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            return nullptr;
        }
        const auto symbol = dlsym(handle, "_ZGVeN16v_erff");
        if (!elf_matches(symbol, 0x24500, libmvec)) {
            dlclose(handle);
            return nullptr;
        }
        return reinterpret_cast<Erf16>(symbol);
    }();
    return fn;
}

float gelu_mul(float x, float gate) {
    return (0.5f * x * (1.0f + std::erf(x * sqrt_half))) * gate;
}

void quantize_exact(const float * activation, const float * gate, Q8Block * out) {
    float values[block_size];
    for (int i = 0; i < block_size; ++i) {
        values[i] = gelu_mul(activation[i], gate[i]);
    }
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(values, out, block_size);
}

__attribute__((target("avx512f,avx512dq")))
void quantize_guarded(const float * activation, const float * gate, Q8Block * out, Erf16 erf) {
    alignas(64) float low[block_size], high[block_size], maximum[block_size], trial[block_size];
    const auto one = _mm512_set1_ps(1.0f);
    const auto minus_one = _mm512_set1_ps(-1.0f);
    const auto error = _mm512_set1_ps(erf_error);
    for (int i = 0; i < block_size; i += 16) {
        const auto x = _mm512_loadu_ps(activation + i);
        const auto g = _mm512_loadu_ps(gate + i);
        if (_mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(8.0f), _CMP_LE_OQ) != 0xffff
                || _mm512_cmp_ps_mask(_mm512_abs_ps(g), _mm512_set1_ps(4096.0f), _CMP_LE_OQ) != 0xffff) {
            quantize_exact(activation, gate, out);
            return;
        }
        const auto estimate = erf(_mm512_mul_ps(x, _mm512_set1_ps(sqrt_half)));
        const auto scale = _mm512_mul_ps(x, _mm512_set1_ps(.5f));
        const auto lower_erf = _mm512_max_ps(minus_one, _mm512_sub_ps(estimate, error));
        const auto upper_erf = _mm512_min_ps(one, _mm512_add_ps(estimate, error));
        const auto l = _mm512_mul_ps(_mm512_mul_ps(scale, _mm512_add_ps(one, lower_erf)), g);
        const auto h = _mm512_mul_ps(_mm512_mul_ps(scale, _mm512_add_ps(one, upper_erf)), g);
        _mm512_store_ps(low + i, _mm512_min_ps(l, h));
        _mm512_store_ps(high + i, _mm512_max_ps(l, h));
        _mm512_store_ps(maximum + i, _mm512_max_ps(_mm512_abs_ps(l), _mm512_abs_ps(h)));
        _mm512_store_ps(trial + i, _mm512_abs_ps(_mm512_mul_ps(_mm512_mul_ps(scale, _mm512_add_ps(one, estimate)), g)));
    }

    const int index = static_cast<int>(std::max_element(trial, trial + block_size) - trial);
    float exact[block_size];
    exact[index] = gelu_mul(activation[index], gate[index]);
    uint32_t evaluated = uint32_t{1} << index;
    float max = std::abs(exact[index]);
    for (int i = 0; i < block_size; ++i) {
        if (i != index && maximum[i] > max) {
            exact[i] = gelu_mul(activation[i], gate[i]);
            max = std::max(max, std::abs(exact[i]));
            evaluated |= uint32_t{1} << i;
        }
    }

    out->scale = ggml_fp32_to_fp16(max / 127.0f);
    const float inverse = max != 0.0f ? (127.0f / max) : 0.0f;
    if (!std::isfinite(inverse)) {
        quantize_exact(activation, gate, out);
        return;
    }
    for (int i = 0; i < block_size; ++i) {
        if (evaluated & (uint32_t{1} << i)) {
            out->values[i] = static_cast<int8_t>(std::nearbyint(exact[i] * inverse));
            continue;
        }
        const float l = std::nearbyint(std::clamp(low[i], -max, max) * inverse);
        const float h = std::nearbyint(std::clamp(high[i], -max, max) * inverse);
        const float selected = l == h ? l : std::nearbyint(gelu_mul(activation[i], gate[i]) * inverse);
        out->values[i] = static_cast<int8_t>(selected);
    }
}

void gelu_mul_q8(ggml_tensor * out, int worker, int workers, void *) {
    const auto * activation = out->src[0];
    const auto * gate = out->src[1];
    const auto erf = vector_erf();
    const bool use_guard = std::fegetround() == FE_TONEAREST && (_mm_getcsr() & 0x8040u) == 0;
    for (int64_t row = worker; row < out->ne[1]; row += workers) {
        const auto * a = reinterpret_cast<const float *>(static_cast<const char *>(activation->data) + row * activation->nb[1]);
        const auto * b = reinterpret_cast<const float *>(static_cast<const char *>(gate->data) + row * gate->nb[1]);
        auto * q = reinterpret_cast<Q8Block *>(static_cast<char *>(out->data) + row * out->nb[1]);
        for (int64_t i = 0; i < out->ne[0]; i += block_size, ++q) {
            if (use_guard) {
                quantize_guarded(a + i, b + i, q, erf);
            } else {
                quantize_exact(a + i, b + i, q);
            }
        }
    }
}

}  // namespace
#endif

ggml_tensor * text_gelu_mul_q8(ggml_context * ctx, ggml_tensor * activation, ggml_tensor * gate) {
#if defined(__linux__) && defined(__GLIBC__) && defined(__x86_64__)
    if (activation->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32
            || !ggml_is_matrix(activation) || !ggml_is_matrix(gate) || !ggml_are_same_shape(activation, gate)
            || !ggml_is_contiguous_rows(activation) || !ggml_is_contiguous_rows(gate)
            || activation->ne[0] % block_size != 0 || ggml_type_size(GGML_TYPE_Q8_0) != sizeof(Q8Block)
            || !vector_erf()) {
        return nullptr;
    }
    ggml_tensor * args[] = {activation, gate};
    return ggml_custom_4d(ctx, GGML_TYPE_Q8_0, activation->ne[0], activation->ne[1], 1, 1,
                         args, 2, gelu_mul_q8, GGML_N_TASKS_MAX, nullptr);
#else
    (void) ctx;
    (void) activation;
    (void) gate;
    return nullptr;
#endif
}

}  // namespace irodori
