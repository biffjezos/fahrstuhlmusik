#include <math.h>

__device__ unsigned int hash_u32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

__device__ float random01(unsigned int x) {
    return (float)hash_u32(x) / 4294967295.0f;
}

__device__ float hann_window(int n, int i) {
    return 0.5f - 0.5f *
        cosf(6.28318530718f * (float)i / (float)(n - 1));
}

// Each GPU thread calculates one frequency bin.
extern "C" __global__ void train_mean(
    float* output,
    const float* frames,
    const float* old_mean,
    int frame_count,
    int bins,
    int old_count
) {
    int bin = blockIdx.x * blockDim.x + threadIdx.x;

    if (bin >= bins) return;

    float sum = old_mean[bin] * (float)old_count;

    for (int f = 0; f < frame_count; ++f) {
        sum += frames[f * bins + bin];
    }

    output[bin] = sum / (float)(old_count + frame_count);
}

// Each GPU thread calculates one adjacent-frame transition.
extern "C" __global__ void train_transitions(
    float* output,
    const float* frames,
    int frame_count,
    int bins,
    int stride,
    int pair_count
) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;

    if (pair >= pair_count) return;

    int first = pair * stride;
    int second = first + 1;

    if (second >= frame_count) return;

    float max_a = 1e-6f;
    float max_b = 1e-6f;

    for (int b = 0; b < bins; ++b) {
        max_a = fmaxf(max_a, frames[first * bins + b]);
        max_b = fmaxf(max_b, frames[second * bins + b]);
    }

    for (int b = 0; b < bins; ++b) {
        float a = frames[first * bins + b] / max_a;
        float c = frames[second * bins + b] / max_b;

        output[pair * bins + b] = (a + c) * 0.5f;
    }
}

// One GPU thread generates each spectral coefficient.
extern "C" __global__ void generate_spectra(
    float* output,
    const float* mean,
    const float* transitions,
    int bins,
    int frame_count,
    int transition_count,
    float temperature
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= frame_count * bins) return;

    int frame = index / bins;
    int bin = index % bins;

    float value = mean[bin];

    if (transition_count > 0) {
        unsigned int seed = (unsigned int)frame + 12345u;

        int a = (int)(hash_u32(seed) % transition_count);
        int b = (int)(hash_u32(seed + 98765u) % transition_count);

        float first = transitions[a * bins + bin];
        float second = transitions[b * bins + bin];

        value = first * 0.92f
              + second * 0.08f * temperature;
    }

    float envelope = fmaxf(mean[bin], 0.0f);

    output[index] =
        fmaxf(value, 0.0f) *
        (0.2f + fminf(envelope, 3.0f) * 0.8f);
}

// GPU inverse spectral reconstruction and overlap-add.
// Each thread produces one output audio sample.
extern "C" __global__ void synthesize_audio(
    float* output,
    const float* spectra,
    int bins,
    int frame_count,
    int nfft,
    int hop
) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;

    int total_samples = frame_count * hop + nfft;

    if (sample >= total_samples) return;

    int first_frame = max(0, (sample - nfft + 1) / hop);
    int last_frame = min(sample / hop, frame_count - 1);

    float sum = 0.0f;
    float normalization = 0.0f;

    for (int frame = first_frame; frame <= last_frame; ++frame) {
        int position = sample - frame * hop;

        if (position < 0 || position >= nfft) continue;

        float time_sample = 0.0f;

        for (int k = 0; k < bins; ++k) {
            float magnitude = spectra[frame * bins + k];

            unsigned int seed =
                (unsigned int)(frame * 104729 + k * 7919 + 1);

            float phase =
                random01(seed) * 6.28318530718f;

            float angle =
                6.28318530718f *
                (float)k * (float)position / (float)nfft
                + phase;

            time_sample += magnitude * cosf(angle);
        }

        time_sample /= (float)bins;

        float window = hann_window(nfft, position);

        sum += time_sample * window;
        normalization += window * window;
    }

    output[sample] =
        normalization > 1e-6f
        ? sum / normalization
        : 0.0f;
}
