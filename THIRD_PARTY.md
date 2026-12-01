# Third-party software, models, and data

Original workshop material is licensed under [Apache-2.0](LICENSE). Upstream terms continue to apply to the following components.

| Component | Use in this lab | Terms and notices |
|---|---|---|
| [Miles](https://github.com/radixark/miles/tree/8e419cc739fb09b5f21085aeacc7f6fd951084e1) | Training driver and public container base | Apache-2.0. Preserve the [license](licenses/Miles-Apache-2.0.txt) and [Miles NOTICE](licenses/Miles-NOTICE.txt), including attribution to Slime, when redistributing covered work. Mark modified upstream files. |
| [SGLang](https://github.com/sgl-project/sglang/tree/fd017154ad278e753c47ee376de611561e2455ea) | Rollout engine in the Miles base | Apache-2.0 for the upstream project. Preserve the [license](licenses/SGLang-Apache-2.0.txt) and relevant copyright and third-party notices when redistributing. |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | Downloaded at image-build time, including the model cards and licenses | Both pinned model repositories supply Apache-2.0 licenses. Retain the corresponding license, copyright notices, model cards, and any applicable NOTICE when redistributing weights in a prebuilt image. [0.6B license](licenses/Qwen3-0.6B-Apache-2.0.txt) · [4B license](licenses/Qwen3-4B-Apache-2.0.txt) |
| [Verifiers](https://github.com/PrimeIntellect-ai/verifiers/tree/6c64ce6a3a01e8edde7c3c0e8e5315fb236e9faa) and the vendored code-golf scorer | Coding task harness and grader | Verifiers 0.2.0 declares MIT. The copied scorer includes the [Prime Intellect copyright and MIT license](environment/vendor/code_golf_v1/LICENSE). Keep that notice with copies. |
| [GSM8K](https://github.com/openai/grade-school-math) and [formatted snapshot](https://huggingface.co/datasets/zhuzilin/gsm8k/tree/0cbd9f31d91ac21a7613dcbc7fef992adac459ae) | Math training and evaluation. The Git checkout contains the selection and hashes. Parquet files are fetched during the image build. | Upstream GSM8K provides the [OpenAI MIT notice](licenses/GSM8K-MIT.txt). The pinned formatted snapshot lists the two Parquet files without a separate license or dataset card. Confirm terms for repackaging that formatted snapshot before distributing a prebuilt image. |
| nginx, Python dependencies, and container layers | Reverse proxy, Jupyter, TensorBoard, model libraries, and GPU runtime | These components retain their own licenses and notices. Keep distribution notices shipped in the image, including applicable NVIDIA software terms. Review the full image inventory for redistribution, including licenses of transitive and system packages. |

The source-build route downloads dependencies directly from their public repositories. A prebuilt image also redistributes those layers, models, and data.

