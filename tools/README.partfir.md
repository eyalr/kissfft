# Partitioned FIR sample

`partfir-float` convolves a mono stream with a real impulse response using
fixed blocks. It reads and writes native-endian, 32-bit float samples
without a header. Input arrives on standard input and output goes to
standard output.

For offline throughput, the bulk `fastconvr` tool is usually faster.

```sh
cmake -S . -B build -DKISSFFT_PARTFIR=ON -DKISSFFT_TOOLS=OFF -DKISSFFT_TEST=OFF
cmake --build build --target partfir
build/partfir-float 128 impulse.f32 < input.f32 > output.f32
```

The Make build can use `make KISSFFT_PARTFIR=1`, which adds
`tools/partfir-float` to the ordinary tool targets. The sample is off by
default and its private state and header are outside the library API.

The block size must be a power of two of at least two samples, and the
impulse must contain at least one complete float. The sample pads a final
partial block, drains the filter and emits exactly input length plus
impulse length minus one samples for nonempty input. An empty stream
emits no samples.

The helper uses uniformly partitioned overlap-add for filters of up to
64 blocks. For longer filters it uses eight small partitions followed
by partitions eight times the block size. The larger tier has an
eight-block delay in the impulse response, so the helper emits its
previously calculated output as each input block arrives. There is no
input lookahead. The last callback in each group does the larger
transform, so CPU work is uneven across callbacks. Use `-u` before
the block size to force uniform processing.

`kiss_partfir_alloc` copies the impulse into its frequency partitions and
allocates all scratch space. Call `kiss_partfir_block` with exactly one
block per call. Identical input and output pointers are supported.
`kiss_partfir_reset` clears the delay and overlap history without
reallocating. Use zero input blocks to drain the remaining output when
embedding the helper in another program.
