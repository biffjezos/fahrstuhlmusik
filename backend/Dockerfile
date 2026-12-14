FROM nvidia/cuda:13.0.0-devel-ubuntu22.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential pkg-config libssl-dev ca-certificates && rm -rf /var/lib/apt/lists/*
RUN curl https://sh.rustup.rs -sSf | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"
WORKDIR /src
COPY Cargo.toml .
COPY src ./src
RUN cargo build --release --features cuda

FROM nvidia/cuda:13.0.0-runtime-ubuntu22.04
WORKDIR /app
COPY --from=builder /src/target/release/trip-hop-backend /app/trip-hop-backend
RUN mkdir -p /app/data
ENV PORT=8080 DATA_DIR=/app/data
EXPOSE 8080
CMD ["/app/trip-hop-backend"]
