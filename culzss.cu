%%writefile lzss_cuda.cu
// lzss_cuda.cu   build: nvcc -O3 lzss_cuda.cu -o lzss_cuda   run: ./lzss_cuda ../enwik8
#include <stdio.h>
#include <stdlib.h>

#define SLICE   16384                   // bytes handled by one thread
#define WINDOW  4096                    // how far back we search for matches
#define THREADS  32                     // threads per block
#define OUT_MAX (SLICE + SLICE/8 + 1)   // worst-case compressed size of one slice

// Each thread compresses its own slice of the input.
__global__ void compress(unsigned char *in, int n, unsigned char *out, int *sizes)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;   // my slice number
    int start = s * SLICE;
    if (start >= n) return;
    int len = min(SLICE, n - start);

    unsigned char *src = in + start;                 // my input
    unsigned char *dst = out + s * OUT_MAX;          // my private output area

    int pos = 0, o = 0, tokens = 0, flag_pos = 0;
    while (pos < len) {
        // 1) find the longest match in the previous WINDOW bytes
        int best_len = 0, best_off = 0;
        int max_len = min(len - pos, 18); 
        for (int w = max(0, pos - WINDOW); w < pos; w++) {
            int l = 0;
            while (l < max_len && src[w + l] == src[pos + l]) l++;
            if (l > best_len) { best_len = l; best_off = pos - w; }
        }

        // 2) write a token; one flag byte describes every 8 tokens
        if (tokens % 8 == 0) { flag_pos = o++; dst[flag_pos] = 0; }
        if (best_len >= 3) {
            dst[flag_pos] |= 1 << (tokens % 8);
            int code = ((best_off - 1) << 4) | (best_len - 3);   // 12-bit offset, 4-bit length
            dst[o++] = code >> 8;
            dst[o++] = code & 0x00ff;
            pos += best_len;
        } else {                                     // literal: flag bit = 0
            dst[o++] = src[pos++];
        }
        tokens++;
    }
    sizes[s] = o;                                    // my compressed size
}

// Each thread decompresses its own slice.
__global__ void decompress(unsigned char *in, int n, unsigned char *out)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    int start = s * SLICE;
    if (start >= n) return;
    int len = min(SLICE, n - start);

    unsigned char *src = in + s * OUT_MAX;
    unsigned char *dst = out + start;

    int pos = 0, i = 0, flags = 0, bits = 0;
    while (pos < len) {
        if (bits == 0) { flags = src[i++]; bits = 8; }   // read next flag byte
        if (flags & 1) {
            int code = (src[i] << 8) | src[i + 1];
            i += 2;
            int off = (code >> 4) + 1;
            int l   = (code & 15) + 3;
            for (int k = 0; k < l; k++) { dst[pos] = dst[pos - off]; pos++; }
        } else {                                         // literal
            dst[pos++] = src[i++];
        }
        flags >>= 1;
        bits--;
    }
}

int main(int argc, char **argv)
{
    if (argc < 4) { printf("usage: %s c|d input output\n", argv[0]); return 1; }
    int compress_mode = (argv[1][0] == 'c');

    if (compress_mode) {
        // ---- read the input file
        FILE *f = fopen(argv[2], "rb");
        fseek(f, 0, SEEK_END);
        int n = ftell(f);
        rewind(f);
        unsigned char *h_in = (unsigned char *)malloc(n);
        if (fread(h_in, 1, n, f) != (size_t)n) { printf("read error\n"); return 1; }
        fclose(f);

        int slices = (n + SLICE - 1) / SLICE;
        int blocks = (slices + THREADS - 1) / THREADS;
        unsigned char *h_comp = (unsigned char *)malloc((size_t)slices * OUT_MAX);
        int *h_sizes = (int *)malloc(slices * sizeof(int));

        // ---- GPU work
        unsigned char *d_in, *d_comp;
        int *d_sizes;
        cudaMalloc(&d_in, n);
        cudaMalloc(&d_comp, (size_t)slices * OUT_MAX);
        cudaMalloc(&d_sizes, slices * sizeof(int));
        cudaMemcpy(d_in, h_in, n, cudaMemcpyHostToDevice);

        compress<<<blocks, THREADS>>>(d_in, n, d_comp, d_sizes);

        cudaMemcpy(h_comp, d_comp, (size_t)slices * OUT_MAX, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sizes, d_sizes, slices * sizeof(int), cudaMemcpyDeviceToHost);

        // ---- write the compressed file: [n][size of each slice][slice data...]
        FILE *out = fopen(argv[3], "wb");
        fwrite(&n, sizeof(int), 1, out);
        fwrite(h_sizes, sizeof(int), slices, out);
        long long total = 0;
        for (int s = 0; s < slices; s++) {
            fwrite(h_comp + (size_t)s * OUT_MAX, 1, h_sizes[s], out);
            total += h_sizes[s];
        }
        fclose(out);

        printf("compression ratio: %.2f%%\n", 100.0 * total / n);
    }
    else {
        // ---- read the compressed file
        FILE *f = fopen(argv[2], "rb");
        int n;
        if (fread(&n, sizeof(int), 1, f) != 1) { printf("read error\n"); return 1; }
        int slices = (n + SLICE - 1) / SLICE;
        int blocks = (slices + THREADS - 1) / THREADS;
        int *h_sizes = (int *)malloc(slices * sizeof(int));
        if (fread(h_sizes, sizeof(int), slices, f) != (size_t)slices) { printf("read error\n"); return 1; }
        unsigned char *h_comp = (unsigned char *)malloc((size_t)slices * OUT_MAX);
        for (int s = 0; s < slices; s++)          // put each slice back at s * OUT_MAX
            if (fread(h_comp + (size_t)s * OUT_MAX, 1, h_sizes[s], f) != (size_t)h_sizes[s]) { printf("read error\n"); return 1; }
        fclose(f);

        unsigned char *h_out = (unsigned char *)malloc(n);

        // ---- GPU work
        unsigned char *d_comp, *d_out;
        cudaMalloc(&d_comp, (size_t)slices * OUT_MAX);
        cudaMalloc(&d_out, n);
        cudaMemcpy(d_comp, h_comp, (size_t)slices * OUT_MAX, cudaMemcpyHostToDevice);

        decompress<<<blocks, THREADS>>>(d_comp, n, d_out);

        cudaMemcpy(h_out, d_out, n, cudaMemcpyDeviceToHost);

        // ---- write the restored file
        FILE *out = fopen(argv[3], "wb");
        fwrite(h_out, 1, n, out);
        fclose(out);
    }
    return 0;
}
