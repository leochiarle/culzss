.PHONY:		cpu-compile cpu-run gpu-compile gpu-run resutls clean clean-all
.SILENT:	cpu-compile cpu-run gpu-compile gpu-run resutls clean clean-all

FILE = 				enwik8
COMPRESSED_CPU = 	res-cpu.txt
COMPRESSED_GPU = 	res-gpu.txt
DECOMPRESSED_CPU =	restored-cpu.txt
DECOMPRESSED_GPU =	restored-gpu.txt

get-all:
	if [ ! -f enwik8.zip ]; then \
		wget https://mattmahoney.net/dc/enwik8.zip && \
		unzip enwik8.zip; \
	fi && \
	if [ ! -f repeat.txt ]; then \
		yes "abcdefghijklmnopqrst" | head -c 100000000 > repeat.txt; \
	fi && \
	if [ ! -d lzss ]; then \
		git clone --recurse-submodules https://github.com/MichaelDipperstein/lzss && \
		git submodule update --init --recursive; \
	fi

cpu-compile:
	cd lzss && \
	make

cpu-run:
	cd lzss && \
	time ./sample -c -i ../$(FILE) -o ../$(COMPRESSED_CPU) && \
	time ./sample -d -i ../$(COMPRESSED_CPU) -o ../$(DECOMPRESSED_CPU) && \
	cd .. && \
	cmp $(FILE) $(DECOMPRESSED_CPU) && echo "CPU round trip OK"

gpu-compile:
	nvcc -O3 -arch=native lzss_cuda.cu -o lzss_cuda

gpu-run:
	time ./lzss_cuda c $(FILE) $(COMPRESSED_GPU) && \
	time ./lzss_cuda d $(COMPRESSED_GPU) $(DECOMPRESSED_GPU) && \
	cmp $(FILE) $(DECOMPRESSED_GPU) && echo "GPU round trip OK"


results:
	ls -l $(FILE) $(COMPRESSED_CPU) $(COMPRESSED_GPU)

clean:
	rm $(FILE)* *.txt

clean-all:
	make clean && \
	rm -rf lzss

