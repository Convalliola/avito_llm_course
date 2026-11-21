FROM vllm/vllm-openai:v0.22.0-cu129@sha256:14f7be59bea024f60a7cb7076ce5666d7c72751354a3db22cb713af28cffa2cf AS base

FROM base AS arctic-build
RUN python3 -m venv --system-site-packages /opt/arctic-build \
    && /opt/arctic-build/bin/pip install --no-cache-dir setuptools wheel ninja cmake nanobind==2.9.2 \
        grpcio-tools==1.71.0 protobuf==5.29.5 \
    && PATH="/opt/arctic-build/bin:${PATH}" CMAKE_BUILD_PARALLEL_LEVEL=2 \
        /opt/arctic-build/bin/pip install --no-cache-dir --no-build-isolation --no-deps \
        --target /opt/arctic arctic-inference==0.1.1

FROM base
RUN python3 -m venv /opt/benchmark \
    && /opt/benchmark/bin/pip install --no-cache-dir aiperf==0.13.0 transformers==5.22.1
ENV PATH="/opt/benchmark/bin:${PATH}"
COPY --from=arctic-build /opt/arctic /opt/arctic

WORKDIR /homework
COPY benchmark.sh load_test.sh serve.sh ./
COPY data ./data
ENTRYPOINT []
CMD ["bash"]
