# Reinforcement learning for tool-using agents with SGLang and Miles

A hands-on course on reinforcement learning (RL) for language-model agents, first taught at AI Dev NYC on December 1, 2026. You train a small model to get better at math and a coding agent that calls a tool, using [SGLang](https://github.com/sgl-project/sglang) as the inference engine and [Miles](https://github.com/radixark/miles) as the RL framework, and you see what makes those runs go right or wrong.

You don't need a GPU to follow it. Every notebook includes the outputs from a full run recorded on one H100 on November 30, 2026.

[Slides from the AI Dev NYC workshop (PDF)](slides/ai-dev-nyc-2026-12-01.pdf)

## Three ways to use this repo

1. **Read it on GitHub.** Open the recorded notebooks in [`reference/`](reference/) to see every result. Start with [00](reference/00_inference_inside_the_rl_loop.executed.ipynb).
2. **Read it offline.** Download the repository ZIP, extract it, and open `offline/index.html` in a browser.
3. **Run it yourself on one H100.** Launch the lab on Brev (below) and run each notebook. About an hour of GPU time for a first pass.

## What you'll learn

Every RL step is a loop: the inference engine (SGLang) generates attempts, a grader scores them, the trainer (Miles) updates the model, and the new weights go back to the engine. The course follows that loop and the places it breaks:

- **Rewards and groups.** GRPO scores each answer against other answers to the same question. A group where every answer is right, or every answer is wrong, teaches nothing.
- **Tool-using agents.** The loss belongs on tokens the model chose. Tool output is supplied by the environment and is masked out; training on it teaches the model the environment, not how to act.
- **Systems.** Where step time and GPU memory go, and what asynchronous rollouts trade: more speed for samples from slightly older weights. Measure the lag, and check that the trainer and the engine agree on each token's probability.
- **Adapting and recovering.** Restarting a run is not restoring it (model, optimizer, scheduler and data position all matter), and the next run should change one variable with a kill criterion written first.

| Module | What you'll do | Notebook | Recorded run |
|---|---|---|---|
| 00 · Inference inside the RL loop | Follow one question through SGLang to a weight update. Runs on a laptop. | [Open](00_inference_inside_the_rl_loop.ipynb) | [Read](reference/00_inference_inside_the_rl_loop.executed.ipynb) |
| 01 · RL loop and rewards | Train Qwen3-0.6B on GSM8K math with GRPO; held-out accuracy went from 764 to 895 of 1,319 in the recorded run. | [Open](01_rl_loop_and_rewards.ipynb) | [Read](reference/01_rl_loop_and_rewards.executed.ipynb) |
| 02 · Tool-using coding agent | Train Qwen3-4B to call a code tool and submit a program; trace which tokens are in the loss. | [Open](02_tool_using_coding_agent.ipynb) | [Read](reference/02_tool_using_coding_agent.executed.ipynb) |
| 03 · Systems and policy consistency | Time a live training job and read a recorded sync vs async comparison. | [Open](03_systems_and_policy_consistency.ipynb) | [Read](reference/03_systems_and_policy_consistency.executed.ipynb) |
| 04 · Adapt, recover, and scale | Read Miles' model and task interfaces and write an experiment card for a new workload. | [Open](04_adapt_recover_and_scale.ipynb) | [Read](reference/04_adapt_recover_and_scale.executed.ipynb) |

## Prerequisites

Comfort with Python and Jupyter, and a general idea of how language models generate text. No prior RL experience is assumed. To run the GPU modules you need a [Brev](https://brev.nvidia.com) account.

## Compute and cost

| | What runs | Hardware |
|---|---|---|
| **No GPU** | Reading every notebook; running module 00 | Any laptop with a browser (and Python for 00) |
| **Minimum to run everything** | Modules 01 to 04 | 1 × H100 80 GB, 16 vCPUs, about 196 GiB host RAM (the coding trainer offloads to CPU), 250 GB disk, stoppable instance |
| **Recommended** | Same | The tested setup above. Other 80 GB-class GPUs are untested. |

**Approximate cost.** A first pass takes about an hour of GPU time: about 30 minutes for the first build, then about 28 minutes to run all five modules. On a stoppable 1 × H100 offer at $5.40/hour (Brev listing, December 1, 2026), that's about $5 to $6. Prices vary by provider and change over time, so check the rate Brev shows before you launch. A stopped instance still pays for its disk.

## Run it on Brev

1. Open the [workshop Launchable](https://brev.nvidia.com/launchable/deploy?launchableID=env-3MsNeHiUnB82pSGwBSyvtTB4VZt) and sign in to Brev. If you have a credit code, redeem it under **Billing > Redeem Code** first.
2. Choose a **stoppable 1 × H100 80 GB** with at least 16 vCPUs, about 196 GiB of RAM and 250 GB of disk, then deploy.
3. In the instance's host terminal, run `cd /home/ubuntu/workspace/sglang-miles-rl-workshop` and `tail -f startup.log`. The first start builds the lab and downloads several gigabytes of models, about 30 minutes. When **Ready** appears, press Ctrl+C.
4. Open the Brev connection for port **8080** and go to **/lab**. Get your token with `cat .workshop-state/jupyter-token` in the host checkout and paste it into the login page. (CLI alternative: `brev port-forward INSTANCE_NAME --host -p 8080:8080`, then visit `http://127.0.0.1:8080/lab`.)
5. Open **START_HERE.md**, pick a module, and use **Run All** in a fresh kernel. Each module starts on its own; a second Run All reuses the finished job.

| Module | Fresh Run All | Repeat Run All |
|---|---:|---:|
| 00 | 4 s | 5 s |
| 01 | 10 min 18 s | 21 s |
| 02 | 8 min 21 s | 6 s |
| 03 | 8 min 55 s | 13 s |
| 04 | 5 s | 5 s |

Times are on one H100 80 GB and exclude the first build (28 min 14 s on November 25). Module 02's recorded command and log paths show internal directory names from this image; launch the job with `agent` as the notebook shows.

## Save and stop

1. Save your notebook and let any running job finish.
2. In the host checkout, run `./launch.sh down`, then `./launch.sh export`, and download the archive it prints. (CLI: `brev copy --host INSTANCE_NAME:/path/printed/by/export ./`.)
3. **Stop the instance** in Brev, or run `brev stop INSTANCE_NAME`, and check that it shows **STOPPED**. Nothing stops it automatically: closing the browser or running `down` does not.

## Keep going

- **Miles:** [github.com/radixark/miles](https://github.com/radixark/miles), and the [Miles command guide](reference/miles-command-guide.md) for every flag this course sets.
- **SGLang:** [github.com/sgl-project/sglang](https://github.com/sgl-project/sglang)
- **Verifiers** (the environment interface module 02 uses): [github.com/PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
- **GRPO:** Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced it.
- **Low-precision RL in Miles:** [End-to-End MXFP8 and NVFP4 RL in Miles](https://www.lmsys.org/blog/2026-07-29-mxfp8-nvfp4-rl) (LMSYS, 2026).
- The same ideas apply in other open RL frameworks, such as verl, SkyRL, prime-rl, TRL and NeMo RL.

## License and redistribution

Original workshop material is licensed under [Apache-2.0](LICENSE). If you distribute a prebuilt image, confirm redistribution terms for the formatted GSM8K snapshot first. Upstream GSM8K has an MIT license, but the pinned Parquet snapshot provides no separate license statement. [Third-party notices](THIRD_PARTY.md) · [Launchable setup](LAUNCHABLE.md)
