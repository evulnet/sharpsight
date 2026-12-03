// A C interface to Signalsmith Stretch for Rust (src/stretch.rs), on interleaved buffers.
// No C++ exception may cross into Rust, so every entry point that can throw catches.

#include "signalsmith-stretch/signalsmith-stretch.h"

#include <cstddef>
#include <new>

namespace {

using Stretch = signalsmith::stretch::SignalsmithStretch<float>;

// Indexes an interleaved buffer as buffer[channel][frame], as the library wants.
template <typename T>
struct Interleaved {
    T *data;
    int channels;

    struct Channel {
        T *data;
        int channels;
        T &operator[](int frame) const { return data[std::size_t(frame) * channels]; }
    };

    Channel operator[](int channel) const { return Channel{data + channel, channels}; }
};

struct Handle {
    Stretch stretch;
    int channels;
    explicit Handle(long seed) : stretch(seed), channels(0) {}
};

}  // namespace

extern "C" {

void *ss_stretch_new(int channels, float rate, long long seed) {
    try {
        auto *h = new Handle(long(seed));
        h->channels = channels;
        h->stretch.presetDefault(channels, rate);
        return h;
    } catch (...) {
        return nullptr;
    }
}

void ss_stretch_free(void *h) { delete static_cast<Handle *>(h); }

void ss_stretch_reset(void *h) { static_cast<Handle *>(h)->stretch.reset(); }

int ss_stretch_input_latency(const void *h) { return static_cast<const Handle *>(h)->stretch.inputLatency(); }

int ss_stretch_output_latency(const void *h) { return static_cast<const Handle *>(h)->stretch.outputLatency(); }

int ss_stretch_block(const void *h) { return static_cast<const Handle *>(h)->stretch.blockSamples(); }

int ss_stretch_interval(const void *h) { return static_cast<const Handle *>(h)->stretch.intervalSamples(); }

int ss_stretch_seek(void *p, const float *input, int frames, double rate) {
    auto *h = static_cast<Handle *>(p);
    try {
        h->stretch.seek(Interleaved<const float>{input, h->channels}, frames, rate);
        return 0;
    } catch (...) {
        return -1;
    }
}

int ss_stretch_process(void *p, const float *input, int in_frames, float *output, int out_frames) {
    auto *h = static_cast<Handle *>(p);
    try {
        h->stretch.process(Interleaved<const float>{input, h->channels}, in_frames,
                           Interleaved<float>{output, h->channels}, out_frames);
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
