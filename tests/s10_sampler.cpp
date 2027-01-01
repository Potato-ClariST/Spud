// Offline fixture generator against Radiance's pinned host sampler (THIRD_PARTY.md).
#include "sample/host_ref.h"
#include <cstdio>

// The unused DRY breaker setup references the engine's logger.
rad::Log rad::log_level() { return rad::Log::Error; }
void rad::log_emit(rad::Log, const char *, int, const char *, ...) {}

int main() {
    const float logits[] = {0.1f, 0.7f, 0.5f, -0.1f, 0.7f, 0.4f};
    rad::SamplingParams sp;
    sp.seed = 42;
    sp.temp = 0.7f;
    sp.top_k = 5;
    sp.top_p = 0.81f;
    sp.min_p = 0.5f;
    rad::HostRefInput in;
    for (int i = 0; i < 16; ++i) {
        in.pos = i;
        std::printf("%d ", rad::host_sample(logits, 6, sp, in));
    }
    std::puts("");
}
