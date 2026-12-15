ARG UBUNTU_VERSION=24.04

# Build llama.cpp from source for optimal CPU performance
FROM ubuntu:${UBUNTU_VERSION} AS build

RUN apt-get update && \
    apt-get install -y gcc-14 g++-14 build-essential git cmake libssl-dev

ENV CC=gcc-14 CXX=g++-14

WORKDIR /build

# llama.cpp pinned to release v0.9.0, fetched by its commit; bump deliberately.
ARG LLAMA_CPP_REF=cd959bae99ff4bed22bef2604f45241c09bbb8c8
RUN git init -q . \
 && git remote add origin https://github.com/ggml-org/llama.cpp.git \
 && git fetch -q --depth 1 origin "${LLAMA_CPP_REF}" \
 && git checkout -q FETCH_HEAD

# Build with CPU backend variants for broad hardware support.
# No embedded web UI: we only proxy llama-server's API, and the prebuilt UI is
# fetched at build time from a Hugging Face bucket by version (our shallow
# fetch asks for "b1", which falls back to "latest"), so it isn't pinned.
RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON && \
    cmake --build build -j $(nproc)

RUN mkdir -p /build/lib && \
    find build -name "*.so*" -exec cp -P {} /build/lib \;

# Runtime image
FROM ubuntu:${UBUNTU_VERSION}

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
        python3 \
        python3-pip \
        python3-venv && \
    pip3 install --break-system-packages "huggingface-hub[hf_xet]==2.6.0" "hf-xet==1.8.0" && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

COPY --from=build /build/lib/ /app/
COPY --from=build /build/build/bin/llama-server /app/llama-server

ENV PATH="/app:${PATH}"
ENV LLAMA_ARG_HOST=0.0.0.0

WORKDIR /app

COPY server.py /app/server.py
COPY start.sh /app/start.sh
RUN chmod +x /app/start.sh

HEALTHCHECK CMD ["curl", "-f", "http://localhost:8080/health"]

EXPOSE 8080

CMD ["/app/start.sh"]
