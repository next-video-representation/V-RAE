# Figure 2 inference speed on one H100

**Question.** How many times faster does CausalOne small L1 produce a 16-frame prediction than the Figure 2 Wan-FM baseline at comparable validation quality?

**Status.** A functional smoke test passed for both inference paths on a shared A100 using untrained generators. GPU contention and initialization make those timings unsuitable for estimating the trained models’ H100 speedup. The dedicated-H100 multiplier remains unmeasured.

## Models and workload

Figure 2 uses the small, velocity-prediction models from [nanovvm-project](https://github.com/next-video-representation/nanovvm-project/tree/08f7d7e8b66da1e2295d718ee8d9905161dc69ff). The name *Wan-FM* below denotes the project’s small DiT with the Wan2.2 VAE. The released TI2V-5B and V-RAE’s x-prediction branch are outside this comparison.

| Setting | CausalOne small L1 | Figure 2 Wan-FM |
| --- | --- | --- |
| Generator | 78.81M parameters, frame-wise autoregressive velocity predictor | 75.31M parameters, joint flow-matching DiT |
| Reference sampling | 16 sequential predictions, native KV cache reset per request | 100 Euler steps for the full future |
| Frozen autoencoder | FLUX.2, BF16 weights in the reviewed implementation | Wan2.2 VAE, FP32 weights in the reviewed implementation |
| Training checkpoint | Original Figure 2 small L1, preferably step 20,000 | Corresponding Figure 2 small FM, same milestone |

Both methods receive one real RGB frame per request at batch one. Predict 16 future RGB frames at 128 × 128 with source frame interval 3. Use the same preprocessing, validation clip IDs, starting frames, request order, BF16 generator autocast and GPU. Verify original config and checkpoint identities against the historical runs before associating a result with Figure 2. [CausalOne config](https://github.com/next-video-representation/nanovvm-project/blob/08f7d7e8b66da1e2295d718ee8d9905161dc69ff/nanovvm/configs/scaling-ladder/small/mix5_small_vpred_interval3_l1_cond1gen16_res128_bs32_lr2e-4_wd0_ep1.yaml) · [Wan-FM config](https://github.com/next-video-representation/nanovvm-project/blob/08f7d7e8b66da1e2295d718ee8d9905161dc69ff/dit/configs/small/mix5_small_fm_wan22_interval3_cond1gen16_res128_bs32_lr2e-4_wd0_ep1.yaml)

## Measure full-clip latency

1. Reserve one full H100 with MIG disabled. Verify exclusive use through the scheduler and check for other compute processes throughout each round. Repeat any round affected by another workload. Record GPU UUID, SKU, memory, clocks, power limit, driver, PyTorch/CUDA versions and attention backend. The inspected PyTorch 2.6.0+cu124 wheel includes native sm_90 kernels. Verify BF16 execution and output geometry on the reserved H100.
2. Load each trained model in a fresh process on that same GPU. Preprocess the first frame and move it to the device before timing. Start a synchronized wall-clock timer with that RGB input ready. Encode the condition, generate the latent clip, decode to RGB, select the 16 future frames, then synchronize and stop. The timing boundary excludes checkpoint loading, file I/O, host transfers, MP4 writing and FVD scoring. Verify the output tensor has shape `[1, 16, 3, 128, 128]` and finite values outside the timer.
3. Record the first call separately. Run ten warm-ups and verify steady timing before collecting 100 requests per configuration. Use four paired rounds with seeds 42–45. Both methods see the same inputs within each round. Reverse the configuration order on alternate rounds to reduce clock and order effects. Record synchronized wall time per request and CUDA-event durations for encoding, generation and decoding. Save the raw rows, input hashes and peak allocated and reserved GPU memory.
4. Compute **speedup = median Wan-FM full-clip time / median CausalOne full-clip time**. Report p50 and p95 in milliseconds and a 95% paired bootstrap interval for the ratio, resampling rounds and matched requests within rounds. Show each round’s ratio so readers can see run-to-run variability. A lower interval bound above 1 supports a speed advantage for that setting.

## Match validation quality

Use the original 2,204 held-out Mix5 clips, the same frozen VideoMAEv2 weights and the same 16 scored frames, excluding the conditioning frame. Evaluate the trained CausalOne checkpoint and Wan-FM at 25, 50, 100 and 200 Euler steps. Keep the Wan-FM checkpoint fixed across the sweep. Use the same evaluation seeds and report FVD variability for stochastic sampling.

Record a numerical FVD target and an acceptable tolerance before looking at the speed–quality sweep. Base the target on the historical trained run and the tolerance on repeated-seed variability. Report the ratio against the 100-step reference. For the quality-matched headline, use the fastest tested Wan-FM setting that meets the agreed quality criterion and verify that CausalOne meets it too. If either method misses the criterion, publish the measured speed–quality points and leave the quality-matched multiplier open.

| Report row | Wan-FM steps | CausalOne / Wan-FM FVD | CausalOne / Wan-FM median clip time | Speedup with 95% interval |
| --- | ---: | --- | --- | --- |
| Figure 2 reference | 100 | Pending | Pending | Pending |
| Matched validation quality | Selected by criterion above | Pending | Pending | Pending |

The multiplier measures the Figure 2 pipelines, including their autoencoders, latent representations and sampling schedules. Report generator-only speedup and the stage breakdown alongside it. An architecture-only claim requires a separate experiment using a common latent representation, compatible trained checkpoints, matched precision and optimization, comparable parameter budgets, and a defined sampler-compute policy.

## Implementation and reproduction

The reviewed inference entry points are [nanovvm/sample.py](https://github.com/next-video-representation/nanovvm-project/blob/08f7d7e8b66da1e2295d718ee8d9905161dc69ff/nanovvm/sample.py) and [dit/sample.py](https://github.com/next-video-representation/nanovvm-project/blob/08f7d7e8b66da1e2295d718ee8d9905161dc69ff/dit/sample.py). Both expose checkpoint loading and latent generation. Their existing FVD latency flags measure latent sampling with one warm-up and three timed calls by default. Use the separate Figure 2 benchmark kit for RGB timing and per-request logging.

On the benchmark machine, unpack the kit, activate the nanovvm-project environment and set the following inputs. Then run `bash run_h100.sh` from the kit directory with a fresh output path.

| Input | Value |
| --- | --- |
| `REPO`, `NANOVVM_MODELS`, `NANOVVM_DATA` | Checkout, frozen weights and dataset roots on the H100 machine |
| `AR_CKPT`, `FM_CKPT` | Verified trained checkpoints for the two Figure 2 runs |
| `POPULATION` | Validation population JSON with accessible source video paths |
| `CUDA_VISIBLE_DEVICES`, `BATCH`, `OUT` | Reserved H100 UUID, batch size 1, fresh output directory |

Run the original FVD evaluators separately for quality. Archive checkpoint and config hashes, the validation manifest and encoder identity, per-request JSON, quality reports, GPU telemetry and the aggregation output with the final figure.

## Published measurement precedents

- Self Forcing measures throughput and first-frame latency on one H100. Its chunk-wise and frame-wise variants rank differently on those metrics, which is why this protocol specifies completion of the entire decoded clip. [Self Forcing, Table 1](https://arxiv.org/pdf/2506.08009)
- APT breaks down one-step video generation on one H100. For a two-second 1280 × 720 clip, the DiT takes 2.65 s and the VAE takes 3.10 s out of 6.03 s total. Decoder cost belongs in a user-visible latency claim. [APT, Table 8](https://arxiv.org/pdf/2501.08316)
- One-Forcing compares one- and four-step schedules on one H200 with 21 latent frames over 20 trials. Its full-clip timings include VAE decoding. [One-Forcing, Table 11](https://arxiv.org/pdf/2605.23458)
