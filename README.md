# Awesome-LLM-for-Autonomous-Driving-Resources
[![Awesome](https://cdn.rawgit.com/sindresorhus/awesome/d7305f38d29fed78fa85652e3a63e154dd8e8829/media/badge.svg)](https://github.com/sindresorhus/awesome)![GitHub stars](https://img.shields.io/github/stars/Thinklab-SJTU/Awesome-LLM4AD?color=yellow) ![GitHub forks](https://img.shields.io/github/forks/Thinklab-SJTU/Awesome-LLM4AD?color=9cf) [![GitHub license](https://img.shields.io/github/license/Thinklab-SJTU/Awesome-LLM4AD)](https://github.com/Thinklab-SJTU/Awesome-LLM4AD/blob/main/LICENSE)

This is a collection of research papers about **LLM-for-Autonomous-Driving(LLM4AD)**. The repository will be continuously updated to track the frontier of LLM4AD (Large Language Models for Autonomous Driving), which encompasses VLM4AD (Vision-Language Models for AD) and VLA4AD (Vision-Language-Action models for AD) as integral components of this unified paradigm.  *Maintained by SJTU-ReThinklab.*


Welcome to follow and star! If you find any related materials could be helpful, feel free to contact us (yangzhenjie@sjtu.edu.cn or jiaxiaosong@sjtu.edu.cn) or make a PR.

## Citation
Our survey paper is at https://arxiv.org/abs/2311.01043 which includes more detailed discussions and will be continuously updated.

If you find our repo is helpful, please consider cite it.
```BibTeX
@misc{yang2023survey,
      title={LLM4Drive: A Survey of Large Language Models for Autonomous Driving}, 
      author={Zhenjie Yang and Xiaosong Jia and Hongyang Li and Junchi Yan},
      year={2023},
      eprint={2311.01043},
      archivePrefix={arXiv},
      primaryClass={cs.AI}
}
```

## Table of Contents
- [Awesome LLM-for-Autonomous-Driving(LLM4AD)](#awesome-llm-for-autonomous-driving-resources)
  - [Table of Contents](#table-of-contents)
  - [Overview of LLM4AD](#overview-of-llm4ad)
  - [Papers](#papers)
  - [Datasets](#datasets)
  - [Citation](#citation)
  - [License](#license)

## Overview of LLM4AD
LLM-for-Autonomous-Driving (LLM4AD) refers to the application of Large Language Models(LLMs) in autonomous driving. We divide existing works based on the perspective of applying LLMs: planning, perception, question answering, and generation. 

![image info](./assets/llm4adpipeline.png)

## Motivation of LLM4AD
The orange circle represents the ideal level of driving competence, akin to that possessed by an experienced human driver. There are two main methods to acquire such proficiency: one, through learning-based techniques within simulated environments; and two, by learning from offline data through similar methodologies. It’s important to note that due to discrepancies between simulations and the real-world, these two domains are not fully the same, i.e. sim2real gap. Concurrently, offline data serves as a subset of real-world data since it’s collected directly from actual surroundings. However, it is difficult to fully cover the distribution as well due to the notorious long-tailed nature of autonomous driving tasks. The final goal of autonomous driving is to elevate driving abilities from a basic green stage to a more advanced blue level through extensive data collection and deep learning.

![image info](./assets/whyllmenhance.png)

## Papers
<details open>
<summary>Toggle</summary>

```
format:
- [title](paper link) [links]
  - author1, author2, and author3...
  - publisher
  - task
  - keyword
  - code or project page
  - datasets or environment or simulator
  - publish date
  - summary
  - metrics
```

- [Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving](https://arxiv.org/abs/2612.29249)
  - Yuxiao Chen, Maximilian Igl, Peter Karkus, Alexander Naumann, Jef Packer, Bertrand Douillard, Michael Watson, Lan Feng, Boris Ivanovic, Marco Pavone
  - Publish Date: 2026.12.17
  - Task: Planning
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - Introduces scalable, model-agnostic closed-loop training infrastructure for high-throughput post-training of large end-to-end autonomous driving policies.
    - Shows that strong flow-matching policies can be post-trained in closed loop with Flow-GRPO and closed-loop supervised finetuning (CL-SFT), including Corrected Self-Distillation (CSD) variants E-CSD and R-CSD.
    - In AlpaSim, R-CSD raises Alpamayo 2 Edge's average distance traveled per incident by 2.6× and improves stop-sign scenario success rate by 6× with less than 3% of the BC compute budget.

- [UniPLM: Unified Physical Language Model for Autonomous Driving](https://arxiv.org/abs/2612.28074)
  - Weixuan Qiao, Zichao Dong, Xiaolu Liu, Xin Zhan, Junbo Chen, Jianke Zhu
  - Publish Date: 2026.12.17
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [NVIDIA PhysicalAI](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
  - Summary：
    - UniPLM is a unified framework that jointly integrates future scene generation, trajectory planning, and scene reasoning within a lightweight 1B-parameter VLM backbone.
    - It introduces a Dual-Phase Spatiotemporal Fidelity Refinement strategy for future frame generation, a World Prior Injection mechanism that injects scene dynamics as priors into the Action Model, and a Physical Quantity Encoder that grounds generation and planning in physical realities.
    - Among reinforcement-learning-free methods, the compact model achieves state-of-the-art results with an 89.7 PDM Score for closed-loop planning on NAVSIM and an FID of 6.1 for future frame generation on NVIDIA PhysicalAI, while task-specific modules avoid catastrophic forgetting.

- [KART: Key-Value Adapter for Rig Transfer to Generalize a Driving VLA Across Vehicle Platforms](https://arxiv.org/abs/2612.28003)
  - HyunSeo Jang, Seung-Hyun Kong
  - Publish Date: 2026.12.17
  - Task: End-to-End
  - Summary：
    - KART studies how the released Alpamayo 2 Edge degrades in closed loop when only the camera rig changes, with scene scores dropping from 0.953 to 0.775 for truck and 0.698 for bus rigs; image reprojection and supervised fine-tuning do not improve closed-loop driving.
    - KART is a key-value adapter for rig transfer that adds a low-rank correction to the cached keys and values read by the frozen action expert, with 4.1M parameters learned from the model's own best samples in simulation.
    - It improves scene score on truck-rig test scenes from 0.670 to 0.732, lowers the at-fault collision rate from 0.144 to 0.096, raises unseen bus-rig score from 0.657 to 0.710, and reduces displacement error by 37% on held-out truck scenes and 14% on a real passenger vehicle.

- [SeamPrune: One Visual-Token Pruner for Any Driving VLA](https://arxiv.org/abs/2612.25979)
  - Jiayan Deng, Zhengnan Deng, Peng Xu, Pei Long, Shaohua Wan
  - Publish Date: 2026.12.16
  - Project Page: [SeamPrune](https://yanyeoo.github.io/)
  - Code: [SeamPrune](https://github.com/Yanyeoo/SeamPrune)
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - SeamPrune learns visual-token importance at the vision-language interface with an 18,561-parameter MLP using 14 width-free statistics, so no language-model layer runs before pruning at test time.
    - On all 11,576 NAVSIM scenarios, retaining half and 30% of visual tokens loses only 0.06 and 0.05 PDMS points, statistically tied with attention-reading SOTA, while achieving 1.27x and 1.45x end-to-end speedups.
    - The same 14-d weights transfer across model scale and family, and a dimension-aligned 11-d variant supports single-frame layouts, closed-loop CARLA, and first-person games without game data.

- [Agent-Guided Ensemble Planning: nuReasoning Challenge 2026 1st Place Solution](https://arxiv.org/abs/2612.24279)
  - Weicheng Zheng, Qiao Sun, Bin Zhang, Baoyun Wang, Wenbo Wang, Fei Su, Yin Zhou, Hang Zhao
  - Publish Date: 2026.12.15
  - Code: [AgenticDrive](https://github.com/Tsinghua-MARS-Lab/AgenticDrive)
  - Task: Planning
  - Summary：
    - Autonomous driving is multimodal, and end-to-end planners including VLA models output trajectory distributions, making selection of the best plan the core problem; pointwise averaging is unsafe when samples split into distinct maneuvers.
    - The method averages VLA samples within a mode and uses a coding agent with tools to choose across modes, pooling 64 samples from each of five diverse VLA models and investigating scenes when the mean is far from every sample.
    - This lifts test planning from 0.7845 with greedy selection to 0.8292, reaches 0.8373 with expanded VQA training, and ranks 1st at 0.8312.

- [Argonaut: Evidence-Aware Multimodal Scenario Mining for Autonomous Driving](https://arxiv.org/abs/2612.23374)
  - Zhijie Qiao, Xiangzhong Ye, Kunda Yang, Jiawei Wang, Henry X. Liu
  - Publish Date: 2026.12.14
  - Code: [Argonaut](https://michigan-traffic-lab.github.io/Argonaut/)
  - Task: Reasoning
  - Datasets: [Argoverse](https://www.argoverse.org/)
  - Summary：
    - Argonaut is an evidence-aware framework for natural-language scenario mining from multimodal autonomous vehicle driving logs.
    - It uses an LLM planner to select retrieval pathways, combining symbolic matching for structured evidence with vision-language reasoning for visual evidence.
    - In the CVPR 2026 Argoverse 2 Scenario Mining Challenge, Argonaut ranks first in log-level retrieval and actor-level tracking, and ablation studies show evidence-aware routing improves all four retrieval metrics.

- [Reins: Agentic Autonomous Driving](https://arxiv.org/abs/2612.22840)
  - Ellington Kirby, Elias Ramzi, Éloi Zablocki, Monika Wysoczanska, Amaia Cardiel, Andrei Bursuc, Alexandre Boulch
  - Publish Date: 2026.12.14
  - Project Page: [Reins](https://valeoai.github.io/Reins/)
  - Code: [Reins](https://github.com/valeoai/Reins)
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Reins evaluates Agentic Autonomous Driving by running a general-purpose agent on closed-loop driving benchmarks, where it observes cameras, calls perception tools, writes code, and commits to a trajectory.
    - In CARLA, Gemini 4 Neon sets a new camera-only state-of-the-art on Bench2Drive and a new state-of-the-art on Fail2Drive long-tail scenarios, ahead of methods using sensors including LiDAR.
    - With privileged perception every agent drives nearly perfectly, and explaining how the controller executes trajectories matters more than improving perception.

- [MARCS: Multi-Agent Reasoning for CARLA Simulations of Autonomous Driving from the Waymo Open Motion Dataset](https://arxiv.org/abs/2612.22690)
  - Nitya Narahari, Prerana Somarapu, Ayush Pandey
  - Publish Date: 2026.12.14
  - Task: Reasoning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - MARCS is an end-to-end multi-agent pipeline that converts annotated real driving scenes from the Waymo Open Motion Dataset into Scenic programs for CARLA.
    - It uses four LLM agents to specify environment, ego vehicle, surrounding vehicle, and interaction elements through YAML templates, followed by rule-based conversion and a fifth agent that writes Scenic code.
    - Evaluated on 46 four-way junction cases, MARCS showed correct yielding in 25 of 26 yielding cases and outperformed one-shot and few-shot baseline pipelines.

- [DriveRSI: Recursive Self-Improvement of World Action Models for End-to-end Autonomous Driving](https://arxiv.org/abs/2612.22613)
  - Zhenjie Yang, Xinqi Wang, Haochen Tian, Caojun Wang, Shaofeng Zhang, Xiaosong Jia
  - Publish Date: 2026.12.14
  - Project Page: [DriveRSI](https://driversi.github.io/)
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveRSI is a recursive self-improvement framework built around a single world action model with a mixture-of-transformers architecture that uses role-specific weights for policy, simulator, and evaluator roles.
    - It iteratively improves through failure mining and joint post-training, using GRPO on failure scenes while jointly training the evaluator on candidate trajectories and their imagined futures.
    - With a single trajectory and no video generation at inference time, DriveRSI achieves state-of-the-art results on NAVSIM navtest, navhard, and HUGSIM.

- [FORGE: Towards Adaptive Symbolic Learning for Multimodal Neuro-Symbolic System with Hierarchical Action](https://arxiv.org/abs/2612.22230)
  - Zihao Deng, Peijun Ye, Renrui Zhang, Jinyi Huang, Yisheng Lv, Shanguang Chen
  - Publish Date: 2026.12.14
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - FORGE is an adaptive multimodal neuro-symbolic learning paradigm that uses an expandable production-rule system as a persistent interface between multimodal perception and action generation.
    - A four-stage auto-formalization workflow converts natural-language experience into a proposition catalog and typed production rules; at inference, a vision-language model grounds rule antecedents and a knowledge base arbitrates compatible rules to condition every denoising step of a diffusion-transformer action generator.
    - Instantiated for autonomous-driving trajectory planning, it extracts 5,678 template-specific rules from the DriveLMM-o1 dataset and achieves average collision rates of 0.23% (UniAD metric) and 0.09% (ST-P3 metric) on the nuScenes open-loop planning benchmark.

- [LaVLA: Learning Latent Reasoning from Evidence-Action Links in Autonomous Driving](https://arxiv.org/abs/2612.21471)
  - Dongqian Guo, Yucheng Zhou, Xingtai Gui, Jikai Wang, Wencheng Han, Zhongying Qiu, Jianfei Yang, Jianbing Shen
  - Publish Date: 2026.12.14
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - LaVLA learns latent reasoning for autonomous driving through supervision construction, decoder capacity control, and evidence-oriented reconstruction, avoiding explicit reasoning-text generation at inference.
    - It constructs supervision traces centered on evidence-action links that connect visual evidence to ego actions or driving constraints, and motivates a lightweight decoder through capacity analysis and controlled experiments.
    - Experiments on NAVSIM, PAI-AV, and AlpaSim evaluate autoregressive and planner-based trajectory outputs, achieving competitive results without future-frame visual supervision during training.

- [DriveDistill: A Unified Distillation Framework for Real-Time Autonomous Driving with Vision-Language-Action Models](https://arxiv.org/abs/2612.21380)
  - Xiangyu Huang, Zhenlin Hua, Qiaoan Shen, Han Zhou, Shounak Sural, Ragunathan Rajkumar
  - Publish Date: 2026.12.14
  - Project Page: [DriveDistill](https://drivedistill.github.io/)
  - Code: [DriveDistill](https://github.com/jehrenstonemann/DriveDistill)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - DriveDistill is a unified distillation framework that preserves driving and reasoning capabilities in lightweight student models while decoupling time-critical action prediction from optional post-hoc language generation.
    - Validated across SimLingo and OmniDrive, it achieves 4.5x and 8.1x faster vision-language inference and accelerates vision-only driving by up to 60.4x and 12.3x relative to full teacher inference.
    - On Bench2Drive, distilled vision-only SimLingo retains a driving score of 87.08 versus 87.75 for the teacher while achieving real-time inference at 17.48 ms/frame; on nuScenes, distilled OmniDrive maintains competitive planning performance and improves language commentary quality.

- [Are We Testing the Target or the Stub? A Study of LLM-Generated Fuzz Harnesses for Autonomous Driving Software Stack](https://arxiv.org/abs/2612.19864)
  - Md Wasiul Haque, Sagar Dasgupta, Mizanur Rahman, Md Rayhanur Rahman
  - Publish Date: 2026.12.12
  - Task: End-to-End
  - Summary：
    - Introduces FIDAGENT, a target-fidelity-centered framework for evaluating agentic fuzz-testing workflows, combining harness generation and repair with an independent multi-level assessment that traces artifacts from source code through compilation, binary provenance, runtime execution, and crash attribution.
    - Demonstrates FIDAGENT on Autoware, evaluating 2,960 harnesses generated for 740 prioritized code sites using two open-weight LLMs with and without static-analysis context, finding that compiler-guided repair improves compilation success while repairs increasingly introduce local substitutes for target implementations.
    - Reveals a gap between build success and actual target execution, with only one of 652 fuzzed harnesses reaching its designated target-file code under the evaluated linking configuration, motivating acceptance criteria that evaluate target fidelity independently of conventional build and fuzzing metrics.

- [ChassisHarness: Physics-Aware Safe Coordination of Autonomous Driving and Intelligent Chassis](https://arxiv.org/abs/2612.19520)
  - Yuan Ji, Ruihai Ma, Junzhi Zhang, Chen Lv
  - Publish Date: 2026.12.12
  - Task: Control
  - Summary：
    - ChassisHarness is a physics-aware control-theoretic harness framework for coordinating decoupled autonomous driving stacks and over-actuated intelligent chassis systems across timescales.
    - Its deterministic safety kernel combines capability estimation, control barrier filtering, dwell-time switching stability, and latency-aware fallback while providing physical capability envelopes for semantic replanning.
    - Closed-loop CarSim co-simulation with live open-weight LLM trials shows eliminated spin-outs, collision-free in-lane passage under inference stalls, hallucinations, and brake degradation, while remaining non-intrusive on nominal dry asphalt.

- [Weight-Space Programming for Autonomous Driving: From Benchmarks to a Real Car](https://arxiv.org/abs/2612.19363)
  - Bhanuteja Vadlamudi, Aron Distelzweig, Faris Janjoš, Andreas Look
  - Publish Date: 2026.12.11
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Weight-space programming (WSP) enables an LLM agent to inspect trained network weights and directly edit a few weights without gradient descent, applied to autonomous driving in open and closed loop.
    - On nuScenes, WSP lowers UniAD's open-loop planning error by 9%, but the improvement does not carry over to closed-loop driving in HUGSIM; editing UniAD directly in HUGSIM improves held-out scenarios of the same traffic types.
    - Edits transfer to similar traffic types but not dissimilar ones; applied to Qwen-Drive on a real 1:6 model car, edits increase starting from standstill in replay from 17% to 92% of frames and stay behind the stop line at a red light in 81% instead of 79%.

- [Learning from Expert Takeovers: Adaptive Single-Stage Post-Training for Closed-Loop Autonomous Driving](https://arxiv.org/abs/2612.17955)
  - Deqing Liu, Yinfeng Gao, Xueyi Liu, Yiqing Zhang, Xun Yang, Wenxin Wen, Zichong Gu, Dong Pan, Ningyu Che, Jie Ling, Qiankun Yu, Qichao Zhang, Dongbin Zhao
  - Publish Date: 2026.12.11
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Proposes Takeover-Driven Supervised-Reinforcement Fine-Tuning (TD-SRFT), an efficient single-stage post-training framework that leverages expert takeover data to address closed-loop distribution shift in end-to-end driving policies.
    - Introduces Competence-Aware Optimization and Data Adaptation (CODA) to suppress uninformative RL updates and adapt sampling toward underperforming semantic scenarios.
    - On Bench2Drive, TD-SRFT improves both VLA policy SimLingo and vision-action policy TFv5, with post-trained SimLingo achieving state-of-the-art performance among VLA driving methods.

- [MCL-VLA: Multiple Choice Driving with Vision-Language-Action Models](https://arxiv.org/abs/2612.17896)
  - Amaia Cardiel, Monika Wysoczańska, Sara Meziane, Ellington Kirby, Éloi Zablocki, Elias Ramzi, Eric Gaussier
  - Publish Date: 2026.12.11
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - MCL-VLA is a driving vision-language-action model trained with Multiple Choice Learning, using a short suffix of learnable queries to predict several trajectories in one forward pass and a winner-takes-all loss to create scene-adaptive anchors.
    - Scoring queries in the same pass choose the trajectory to execute, adding only 4% more time per step than a single-trajectory model, while the hypotheses specialize by speed (fast, medium, slow) without role supervision.
    - It achieves the highest driving score and success rate among image-only VLAs on Bench2Drive, generalizes best among image-only methods in Fail2Drive, and transfers zero-shot to real-world scenes reconstructed in AlpaSim.

- [DriveVerse: Agentic Driving World Modeling for Generation, Simulation and Evaluation](https://arxiv.org/abs/2612.17071)
  - Tianyi Yang, Chenjin Wang, Zexuan Wen, Tiangang Luo, Tianle Chen, Zihan Zhou, Jun Gao, Wenzheng Chen
  - Publish Date: 2026.12.10
  - Task: Planning
  - Summary：
    - DriveVerse is an agentic driving world model that autonomously constructs safety-critical scenarios and supports closed-loop interaction with driving policies.
    - Built around a shared harness, it integrates VLM-based subagents, a traffic execution layer, and a controllable multi-view video generator, with an inner interaction loop for event composition, online actor control, state updates, and multi-view synthesis, plus an outer refinement loop using reference-grounded solvability assessment and experience memory.
    - The authors construct the DriveVerse Benchmark of 90 Waymo-grounded scenarios featuring compound traffic conflicts; across 720 closed-loop rollouts, eight driving-policy configurations achieve only 20–50% success rates, exposing substantial capability gaps.

- [DriveSurgeon: LLM Agents Repair Autonomous Driving Policies by Weight Space Editing](https://arxiv.org/abs/2612.16385)
  - Zirui Li, Zhiqi Mao, Dongming Wu, Qihang Huang, Zhan Chen, Zhidong Wang, Zitong Shan, Ziwei Liu, Chen Lv
  - Publish Date: 2026.12.10
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - DriveSurgeon is presented as the first application of weight-space programming to end-to-end autonomous driving, where an LLM agent repairs a frozen driving policy by directly editing a few weights without backpropagation or expert actions in the failing situation.
    - In CARLA, editing 265 of the 69 million parameters of a TransFuser v6 policy raises strict success on cut-in-and-brake routes from 25.0% to 83.3%, with no route broken and 93.6% completion on 141 ordinary routes.
    - In MetaDrive, all 18 sessions improve a policy under localization drift, and retention checks double drifted success from 21.0% to 42.9% while clean success remains 98.8%.

- [GeoAuto: Output-Level Geometry Supervision for Driving VLAs](https://arxiv.org/abs/2612.15210)
  - Feng Qiao, Wei Liu, Mingdian Liu, Chongruo Wu, Chenxi Lin, Qirui Wu, Jinyun Zhou, Yikai Wang, Yifeng Xiong, Nathan Jacobs, Jian Huang, Xianming Liu, Hang Zhang
  - Publish Date: 2026.12.09
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - GeoAuto supervises geometry at the output level: the VLM predicts a metric point map from its own visual tokens, while an occupancy expert predicts class-agnostic occupancy and scene flow.
    - Geometry targets are built offline from LiDAR and 3D boxes, and all geometry heads are removed after training, leaving a camera-only VLA with the inputs and latency of its base model.
    - Output-level supervision improves planning at no inference cost, whereas input- and feature-level geometry injection fail to improve planning despite added latency and memory usage.

- [See Together, Understand Better, Drive Smarter: A Vision-Language Reasoning and Planning Benchmark for Cooperative Autonomous Driving](https://arxiv.org/abs/2612.14725)
  - Ying Yuan, Wenze Zhang, Chunmian Lin, Lei Yang, Chuang Zhang, Kan Guo, Zhanwen Liu
  - Publish Date: 2026.12.09
  - Task: Planning
  - Summary：
    - Introduces CoVL-Bench, the first vision-language reasoning and planning benchmark for cooperative autonomous driving, built with a human-in-the-loop pipeline and the CoVL-QA dataset containing over 10K viewpoint-specific scene descriptions and 164K Q&A pairs.
    - Proposes CoVL-Drive, an open-ended scene comprehension and end-to-end motion planning framework incorporating cross-view grounding and adaptive interaction modeling.
    - Demonstrates state-of-the-art reasoning and planning performance, with relative reductions in average L2 error and collision rate of 35.8% and 95.0%, respectively.

- [InteractVLA: Self-Improving Autonomous Driving through Imagined Interaction](https://arxiv.org/abs/2612.14504)
  - Pin Tang, Guoqing Wang, Xiangxuan Ren, Haoyu Zhao, Guodongfang Zhao, Liping Hou, Chao Ma
  - Publish Date: 2026.12.09
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - InteractVLA is a framework for self-improving autonomous driving through imagined interaction, converting action-conditioned future transitions into multi-step policy-induced experience for policy optimization.
    - It introduces an Asymmetric Action-Transition Dual Transformer for joint action generation and transition modeling in one forward pass, compact transition tokens, interaction-aware feedback, and an interaction-specific return-to-go objective under GRPO.
    - InteractVLA achieves 93.2 PDMS on NAVSIM v1, 41.2 EPDMS on NAVHARD, and a 91.13 Driving Score on Bench2Drive, plus 88.3 PDMS under 5-second continued planning on NAVSIM.

- [Scalable Rollout Generation for Generative Driving Simulators](https://arxiv.org/abs/2612.13933)
  - Shashanka Venkataramanan, Davide Abati, Fatih Porikli, Amirhossein Habibian
  - Publish Date: 2026.12.08
  - Task: Planning
  - Summary：
    - Introduces Speculative Rendering, a rollout generation framework inspired by speculative decoding that speculates future simulation states and renders future observations in parallel with planner execution.
    - Uses a verifier to check whether speculated states remain sufficiently close to realized states, discarding speculative renders and resynchronizing simulator state when divergence exceeds an acceptance threshold.
    - Evaluated for GRPO post-training of AutoVLA with WorldEngine, reducing mean simulation-step latency from 364 to 138 ms and rollout-generation cost by 42%, while improving PDMS on navtest-failure by 12.66% and remaining within 1% of standard sequential rendering.

- [HARP: Hindsight Reflection Autonomously Improves Robot Policies](https://arxiv.org/abs/2612.13865)
  - Catherine Glossop, Celine Tan, Surya Krishnapillai, Kyle Stachowicz, Sergey Levine
  - Publish Date: 2026.12.08
  - Task: Control
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - HARP is a general framework for autonomous improvement of language-conditioned robot policies through hindsight reflection using a vision-language model's prior knowledge and semantic reasoning.
    - It converts reflected feedback into subtask-level corrections aligned with an overall task strategy, supervising updates to a high-level policy that guides a language-conditioned low-level policy.
    - FLUTE, a VLM-based foresight critic, applies best-of-N selection at inference time; when instantiated for autonomous driving, HARP and FLUTE improve over the base

- [EventPilot: Event Cameras for Dynamic Driving Reasoning and Planning](https://arxiv.org/abs/2612.13599)
  - Dongyue Lu, Guian Fang, Ao Liang, Wei Chow, Lingdong Kong, Camille Simon Chane, Wei Tsang Ooi
  - Publish Date: 2026.12.08
  - Project Page: [EventPilot](https://eventpilot-drive.github.io/)
  - Code: [EventPilot](https://github.com/DylanOrange/EventPilot)
  - Task: Planning
  - Datasets: [EventPilot](https://huggingface.co/datasets/dylanorange/EventPilot)
  - Summary：
    - EventPilot is a large-scale benchmark for dynamic driving reasoning and planning with event cameras grounded solely in physical and geometric truth, containing 1.76M question-answer pairs over 21 types across eight real and simulated driving datasets.
    - EventPilot-VLM integrates events into a pretrained VLM through gated local event injection and compact global temporal tokens, enabling single-stage training without separate alignment.
    - The model achieves state-of-the-art performance across conditions, with substantial gains on degraded frames, real adverse scenes, and barely visible targets, and lowers open-loop planning error without ego status.

- [OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams](https://arxiv.org/abs/2612.13518)
  - Jianxin Zhao, Mohammad Khoshkdahan, Jiawen Meng, Lei Wan, Jon Crowcroft, Alexey Vinel
  - Publish Date: 2026.12.08
  - Task: Planning
  - Summary：
    - OverDrive is a system for serving vision-language driving programs on continuous camera streams, using a common program description to identify per-frame work and search offline for faster implementations faithful to the original.
    - Online, OverDrive produces schedules that keep the vehicle's trajectory fresh, addressing strict real-time latency requirements where batching and frame dropping are inadequate.
    - It achieves single-frame speedups of 1.5-1.9x on four driving programs, 1.20x over expert optimization on another, and 1.41x faster than a standard autotuner, while raising the fraction of time the vehicle holds a fresh enough trajectory from at most 3% to 49-63%.

- [BATPriors: Learning Behavior-Aware Trajectory Priors for End-to-End Autonomous Driving](https://arxiv.org/abs/2612.13257)
  - Haojie Gui, Kai Yang, Yuansheng Lian, Anyou Wang, Ning Deng, Mengchi Cai, Junjie Zhang, Xiaolin Tang, Meng Li, Shen Li
  - Publish Date: 2026.12.08
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - BATPriors is an end-to-end planning framework that generates scene-conditioned trajectory priors for distinct driving behaviors, where each learnable behavior query represents a combination of lateral and longitudinal maneuvers and attends to hidden representations from multiple layers of a vision-language model.
    - Building on behavior-conditioned trajectory priors, it generates multiple candidate trajectories per driving behavior and refines them using local BEV features sampled within vehicle-geometry-aware regions to capture spatial relationships with roads and traffic participants at future poses.
    - BATPriors achieves a PDMS of 92.7 on NAVSIM v1 and an EPDMS of 89.3 on NAVSIM v2.

- [Glance to Update, One Pass to Decide: Real-Time Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2612.12009)
  - Arash Akbari, Nirav Savaliya, Vikrant Nagpure, Haruya Ishikawa, Yuki Kizumi, Yanzhi Wang, Nakul Agarwal
  - Publish Date: 2026.12.07
  - Task: End-to-End
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - GlanceDrive is an acceleration framework for driving Vision-Language-Action models built from three components: Glance, which uses a small encoder to summarize changes since the last Look as compact delta tokens read through gated attention alongside cached Look context; a Gaze Policy that dynamically selects Look, Glance, or Hold; and One-Pass Decide, which scores candidate decision phrases in a single forward pass and plans from the selected phrase's cached representation.
    - The paper introduces a real-time AlpaSim protocol that advances the vehicle on its previous plan during measured inference delays, exposing consequences hidden by standard evaluation that pauses for predictions.
    - Across PhysicalAI-AV and nuReasoning, open-loop speedups in average computation per timestep reach 9.3-10.1× for Alpamayo 1.5, 2.0-2.2× for FlashDrive, and 6.1-8.6× for Qwen-Drive-1.0, with comparable or lower minADE and improved nuReasoning planning scores; on closed-loop AlpaSim it maintains comparable driving quality at 4.5× lower simulation-step latency.

- [Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds](https://arxiv.org/abs/2612.11222)
  - Hyunwook Choi, Jungho Lee, Hyunsung Kim, Dahyun Chung, Geon Yeong Park, Seungryong Kim, Jin-Hwa Kim, Dongyoon Han, Sangdoo Yun
  - Publish Date: 2026.12.07
  - Task: Prediction
  - Summary：
    - Seoul Drive Model is a programmable driving world model that grounds both the streets and traffic of Seoul by coupling a city-scale traffic simulation with video generation.
    - An LLM server agent turns each natural-language what-if request into an executable program and corrects it based on the simulated outcome, while client agents drive surrounding vehicles and react only to what they observe.
    - A video generator conditioned on the simulated state and street-view images renders this world from any vehicle and moment, with Consensus Cache storing vehicle and scene appearance so independently generated views show one consistent world.

- [ActionTTT: Geometry-Grounded Test-Time Training for Driving Action Models](https://arxiv.org/abs/2612.11112)
  - YiZhan Qu, Ziming Liu, Di Yang, Qinghong Sun, Leichen Wang, Hao Sun, Guangyu Gao, Junliang Xing
  - Publish Date: 2026.12.07
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - ActionTTT is a geometry-driven test-time training framework that freezes the pretrained action model, retains its original decoder for a reference trajectory, and adds a lightweight TTT trajectory head on backbone features.
    - Offline training supervises the post-update trajectory with ground-truth driving examples by backpropagating through a single network parameter update, teaching the head to translate geometric feedback into trajectory-scene-consistent corrections.
    - For camera-only input, DepthTTT lifts 2D images to 3D metric obstacle points through a one-step depth-head update under odometry-scaled reprojection, while PointAhead forecasts 4D time-indexed obstacle points to align geometric feedback with future waypoints; ActionTTT reaches state-of-the-art performance on NAVSIM and Bench2Drive and reduces closed-loop collisions.

- [An Intention and Interaction-Driven Fast-Slow Decision-Making System for Autonomous Driving Under Human Uncertainty](https://arxiv.org/abs/2612.09686)
  - Hai Lin, Shiyu Fang, Jiarui Zhang, Zhoudong Yan, Yiming Cui, Peng Hang, Jian Sun
  - Publish Date: 2026.12.06
  - Code: [llmgame](https://github.com/RedwhiskeredBulbul/llmgame)
  - Task: Planning
  - Summary：
    - Proposes an intent-conditioned fast-slow decision-making framework that integrates LLM reasoning with Bayesian games to unify intention understanding and interactive decision-making.
    - Uses a slow system to map passenger preferences and surrounding-vehicle intentions to driving-style parameters and behavioral-type distributions, conditioning a fast system that optimizes lateral maneuvers and longitudinal acceleration under safety and motion constraints.
    - Demonstrates improved task success and traffic efficiency while maintaining safety and ride comfort, with adaptation to changing passenger requests and surrounding-vehicle behavior, confirmed in field interactions in Tongji Smart Town.

- [CoDriveD2T: A Decision-to-Trajectory Grounding Framework for LLM-Based Cooperative Autonomous Driving](https://arxiv.org/abs/2612.09397)
  - Zhe Huang, Zhaoxin Fan, Yongcai Wang, Shuo Wang, Kejian Wu, Xuan Zhao, Lei Wang
  - Publish Date: 2026.12.06
  - Task: Planning
  - Summary：
    - CoDriveD2T is a decision-to-trajectory grounding framework for LLM-based cooperative autonomous driving that addresses the consensus-to-execution gap.
    - It includes an LLM-based Consensus Decision Making module that incorporates vehicle dynamics knowledge to reduce unsafe consensus.
    - It also uses Ordered Boundary Alignment and Semantics-guided Trajectory Refinement to align high-level decisions with kinematic stages and guide executable trajectory refinement.

- [Fail to See or Fail to Reason? Probing VLMs on Driving VQA with Tool-Derived Scene Text](https://arxiv.org/abs/2612.08390)
  - Jie Zhu, Xingpeng Sun, Yibo Yang, Xin Li, Wenbin He, Xiaoming Liu, Liu Ren
  - Publish Date: 2026.12.04
  - Task: VQA
  - Summary：
    - Introduces DriveTLM, a training-free probe that replaces images with structured scene text produced by off-the-shelf tools and a deterministic textualizer to investigate whether VLMs are limited by perception or reasoning in driving VQA.
    - Shows that scene text can replace visual input, outperforming direct image input and matched prompting baselines on DriveBench and improving video answering on LingoQA.
    - Finds that ground-truth scene facts improve performance across tasks (largest gains in Perception), while stronger answering models primarily benefit Planning, and combining scene text with images further improves performance.

- [Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving](https://arxiv.org/abs/2612.07060)
  - Yifeng Xiong, Chenxi Lin, Feng Qiao, Wei Liu, Yikai Wang, Xiaohui Xie, Xianming Liu, Hang Zhang
  - Publish Date: 2026.12.04
  - Task: End-to-End
  - Summary：
    - RIDE is a framework that internalizes explicit reasoning into latent decision tokens, avoiding reasoning traces at inference while preserving reasoning benefits for planning.
    - It uses slow and fast structurally identical VLM paths; the slow path compresses driving context and verified reasoning into latent tokens, and the fast path is self-distilled from it to match those tokens using only driving inputs.
    - At inference, the fast path requires only one serial VLM backbone pass, and on WOD-E2E the 2B model achieves a test Rater Feedback Score of 8.0163 with substantially lower latency.

- [Clutch: Reasoning by Consequence with Selective Chain-of-Thought for Driving VLAs](https://arxiv.org/abs/2612.06901)
  - Jacob Yeung, Wenyuan Zhang, Nadine Chang, Michael J. Tarr, Deva Ramanan, Jose M. Alvarez, Pichao Wang, Ke Chen
  - Publish Date: 2026.12.04
  - Project Page: [Project Website](https://jacobyeung.org/clutch/)
  - Task: Planning
  - Summary：
    - Clutch studies when chain-of-thought reasoning helps or harms driving VLAs, finding CoT improves performance when the car must act but degrades lane-keeping performance.
    - It trains a router that selects between trajectories generated with and without CoT so the car does not act on an incorrect CoT.
    - Counterfactual supervision removes the decoder's shortcut of relying on sensor input, and Clutch outperforms always and never using CoT across every evaluated VLA.

- [DriveZip: Geometry- and Semantics-Guided Visual Token Compression for Driving Vision-Language-Action Models](https://arxiv.org/abs/2612.06007)
  - Lin Sha, Qinghai Miao, Min Huang, Wei Ji, Chaoyang Zhao, Haiyun Guo, Jinqiao Wang
  - Publish Date: 2026.12.03
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveZip is a geometry- and semantics-guided visual token compression framework that operates within the vision transformer to reduce computation in subsequent visual blocks and the language model.
    - It combines predicted actor and road support with visual diversity for representative token selection, and uses image-plane proximity plus predicted relative depth for patch grouping with aggregation weights learned under the trajectory planning objective.
    - At 10% post-compression token retention, DriveZip achieves the lowest average collision rates among evaluated compression methods on nuScenes planners, reaches 87.55 PDMS on NAVSIM, and delivers end-to-end speedups of 1.32--1.64x across four inference configurations.

- [DriveSink: Visual Token Compression with Attention-Sink Compensation for Driving MLLMs](https://arxiv.org/abs/2612.05634)
  - Qianlong Yang, Xiaozhen Qiao, Ziheng Jiao, Yanlun Peng, Qian Zhou, Hongyuan Zhang, Xianda Guo
  - Publish Date: 2026.12.03
  - Code: [DriveSink](https://github.com/msls38/DriveSink)
  - Task: Reasoning
  - Summary：
    - DriveSink is a visual token compression framework for autonomous-driving MLLMs that separates token selection from information compensation.
    - It derives a unified relevance score from token utility and view-wise scene importance, retains diverse task-relevant visual evidence, and summarizes remaining information into the BOS attention sink.
    - Experiments on four driving benchmarks show robust performance with only 10%--25% of visual tokens and up to a 3.19× prefill speedup with negligible additional overhead.

- [UniCORN: Unified Vision-Centric 4D Occupancy Forecasting and ReasoNing for Autonomous Driving](https://arxiv.org/abs/2612.05416)
  - Yuxiang Yang, Jiaru Zhong, Huaiyuan Xu, Junliang Chen, Yi Wang, Lap-Pui Chau
  - Publish Date: 2026.12.03
  - Project Page: [UniCORN](https://metarobo.github.io/UniCORN/)
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - UniCORN is a vision-centric framework that unifies 4D occupancy forecasting and reasoning within a consolidated Vision-Language Model by aligning 4D geometric representations and textual semantics in a shared latent space.
    - It introduces DriveReason-4D, a large-scale temporally grounded 4D VQA benchmark with over 102K future-oriented QA pairs and human-verified Chain-of-Thought rationales.
    - Experiments on nuScenes, OpenOccupancy, and DriveReason-4D show competitive or better performance in both 4D occupancy forecasting and future-oriented scene reasoning.

- [OccReason-KITTI: A Benchmark for 3D Occlusion Reasoning](https://arxiv.org/abs/2612.05038)
  - Zhenyu Li
  - Publish Date: 2026.12.03
  - Task: Reasoning
  - Datasets: [KITTI](https://www.cvlibs.net/datasets/kitti/)
  - Summary：
    - OccReason-KITTI audits 36,134 SemanticKITTI queries and builds OccReason-KITTI-Clean with 25,765 QA pairs using single-scan visible anchors, chance-level text gates, and coordinate-matched occluded-hazard tests.
    - It proposes Dual-Head QG-3DGC, combining query-guided 3D frustum completion, differentiable Beer-Lambert attenuation, metric context-halo RoI pooling, stop-gradient \((U_{\text{env}}, U_{\text{model}})\) heads, and a 36-token Qwen2.5-VL-7B LoRA bridge.
    - QG-3DGC dominates occluded hazard risk on Val and blind tests, while 3D-RoI LoRA surpasses RGB-Only LoRA on unseen routes.

- [Coarse-to-Refine: Trajectory Self-Refinement in Single Autoregressive Pass for Driving VLA](https://arxiv.org/abs/2612.04922)
  - Canyu Chen, Yuguang Yang, Jianing Pang, Zhewen Tan, Cheng Chi, Chunyang Liu, Kehua Sheng, Linlin Yang, Xiaoyan Luo, Bo Zhang, Yan Wang, Baochang Zhang
  - Publish Date: 2026.12.03
  - Project Page: [C2R](https://mashiroln.github.io/coarse2refine/)
  - Code: [C2R](https://mashiroln.github.io/coarse2refine/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - C2R is a trajectory self-refinement framework for driving VLA that predicts a coarse trajectory, performs explicit reasoning over it, and generates a refined trajectory autoregessively in a single pass.
    - The refinement formulation improves imitation learning while enabling reinforcement learning to leverage reasoning content for further optimization.
    - C2R achieves state-of-the-art VLA performance across standard and challenging benchmarks, with 92.1 PDMS on NAVSIM v1, 90.4 EPDMS† on NAVSIM v2, and 49.6 EPDMS on NavHard.

- [Look or Wait: Dispersion-Gated Sensor Acquisition for Driving Vision-Language-Action Models](https://arxiv.org/abs/2612.04672)
  - Cigdem Kokenoz, Alkim Domeke, Christopher Salas, Long Cheng, Mert D. Pesé, Bing Li
  - Publish Date: 2026.12.02
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes using a driving VLA model's own pre-action sampling dispersion as a signal for sensor insufficiency, deciding when to look, when to wait, and which sensor to acquire.
    - Shows that split-half dispersion predicts committed-plan error and camera benefit, with a calibrated threshold enabling camera use on 30% of frames while capturing 43% of the benefit and deferral closing 43% of the oracle risk-coverage gap.
    - Replicates the loop with LiDAR on a truncated-diffusion NAVSIM planner, where dispersion outperforms mode-based uncertainty, and confirms through audits that the signal is information rather than an order-statistics artifact.

- [ConVeRT: Verifying Offline VLM Constraints for Weather-Aware Driving Policy Fine-Tuning](https://arxiv.org/abs/2612.04460)
  - Hao Cheng, Zhouqiao Zhao, Zijin Wang, Xishun Liao
  - Publish Date: 2026.12.02
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [CARLA](https://carla.org/)
  - Summary：
    - Proposes an offline framework where a frozen VLM proposes scene-dependent driving constraints from nuScenes frames, and a rule-based verifier rejects proposals that violate safety floors or weather-related limits.
    - Fine-tunes the pretrained CaRL planner with PPO-Lagrangian in CARLA and compares VLM-generated constraints against a hand-written weather table.
    - Reports that constrained groups reduce collisions relative to CaRL but cost progress; VLM-constrained planners show fewer collisions at the lower multiplier cap, though this advantage is not attributed to the VLM’s judgment.

- [SafeRoute-MoE: Safety-Criticality-Aware Deterministic Routing for Real-Time Driving Vision-Language-Action Models](https://arxiv.org/abs/2612.03080)
  - Zikun Guo, Chongchong Song, Minglan Chen, Jinyou Zhai, Rongjin Zou
  - Publish Date: 2026.12.02
  - Task: End-to-End
  - Summary：
    - Introduces a dual-channel deterministic routing head for real-time driving VLAs that decouples a multi-query spatial-attention criticality gate from semantic skill routing and deterministically overrides the skill router to activate an isolated safety expert.
    - Evaluated over nine real-time settings across Qwen-Drive, AutoVLA, and Impromptu-VLA, ranking first in Col@2%FB on seven settings and lowering collision rates by up to 8.82 percentage points.
    - Adds 1.44 to 1.51 ms latency on routine frames and 0.66 ms on emergency overrides while preserving normal-driving trajectory accuracy and generalizing under physical occlusion and fog.

- [Loop2Scenic: A Self-Refining Agentic Framework with Closed-Loop Visual Feedback for Multimodal Safety-Critical Driving Scenario Generation](https://arxiv.org/abs/2612.02878)
  - Yuan Gao, Chen Li, Lim Yung Loon, Finn Rasmus Schäfer, Felix Jahncke, Mattia Piccinini, Qunying Song, Sebastian Schmidt, Johannes Betz
  - Publish Date: 2026.12.01
  - Project Page: [Loop2Scenic](https://tum-avs.github.io/Loop2Scenic/)
  - Task: Reasoning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Loop2Scenic is a self-refining agentic framework for multimodal safety-critical driving scenario generation that combines text, image, and video inputs with retrieval-augmented generation and closed-loop visual feedback.
    - It retrieves a Scenic program as a seed, executes it in CARLA, and uses a vision-language model critic to evaluate rendered views and actor trajectories for acceptance, targeted repair, or regeneration.
    - It introduces a 250-query multimodal benchmark and reports 100% compilation success rate and 80.2% framework accuracy after five rounds, with lower SafeBench scores than four baselines.

- [You Better Be Sure: Evaluating Corrective Input Text on Driving-Based VLA Models](https://arxiv.org/abs/2612.02825)
  - Christopher Salas, Alkim Domeke, Arpan Bansal, Cigdem Kokenoz, Bing Li, Mert D. Pesé, Long Cheng
  - Publish Date: 2026.12.01
  - Task: End-to-End
  - Summary：
    - Evaluates whether driving Vision-Language-Action models discard superseded navigation commands or exhibit residual trajectory shifts toward withdrawn maneuvers.
    - Uses fixed-observation open-loop protocols to evaluate Alpamayo1.5, Alpamayo2, AutoVLA, and LMDrive on 200 turn-approaching scenes across 23 navigation-text conditions covering directional repairs, timing and distance corrections, and wording controls.
    - Finds that explicit corrections fail to eliminate motion toward withdrawn turns, corrective wording can erase the benefit of language guidance, and low perturbation sensitivity can mask weak instruction following.

- [Learning from Failures via Privileged Self-Distillation in VLAs for Autonomous Driving](https://arxiv.org/abs/2612.02720)
  - Milan Ganai, Brett Barkley, Katie Luo, Dragomir Anguelov, Mingxing Tan, Payam Nikdel, Kaylee Burns
  - Publish Date: 2026.12.01
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CritiqueWheel is a critique-privileged self-distillation framework that uses textual critiques of a VLA model's failure trajectories as privileged supervision for trajectory-producing autonomous driving VLAs.
    - After pretraining a driving VLA, the method mines poor trajectory predictions and uses a VLM critic with ground-truth trajectories to diagnose errors, then distills a privileged teacher into a student that receives only deployment-time inputs.
    - A privileged information bottleneck regularizes the teacher toward the original unprivileged VLA, and experiments show improvements on WOD-E2E and NAVSIM while highlighting a trade-off between exploiting corrective feedback and preserving distillability.

- [Trailblazer: Speculative Trajectory Decoding for Faster Autoregressive Driving VLAs](https://arxiv.org/abs/2612.01806)
  - Haibo Hu, Lianming Huang, Qiao Li, Chun Jason Xue
  - Publish Date: 2026.12.01
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Trailblazer is a speculative decoding framework for faster autoregressive driving VLAs, using a lightweight draft to propose a candidate trajectory for a frozen target model to verify and complete.
    - It uses a compact draft head that reuses multimodal prefill features and ego-motion inputs, combining a kinematic prior with learned coordinate residuals, supervised by trajectories from the frozen target's per-step Top-1 token selection.
    - Experiments on nuScenes achieve 2.17x and 2.89x decoding speedups, with 1.65x and 2.73x end-to-end speedups and small changes in waypoint L2 error and collision rate.

- [Used Is Not READ: Testing LiDAR and Radar Grounding in Driving VLMs](https://arxiv.org/abs/2612.01612)
  - Finn Rasmus Schäfer, Kaan Becker, Yuan Gao, Dingrui Wang, Mattia Piccinini, Stephan Günnemann, Sebastian Schmidt, Johannes Betz
  - Publish Date: 2026.12.01
  - Task: Perception
  - Summary：
    - Introduces READ (Replace, Erase, Anchor, Degrade), a framework that replaces, removes, and degrades inputs to test whether driving VLMs accurately report LiDAR and radar distance and motion measurements against reference readers.
    - Introduces Unboxed, a benchmark asking whether LiDAR-observed road regions contain obstacles missing from supplied detections, using the same top-down grid of laser-beam returns as learned vectors, an image, or text.
    - Finds that VLMs use but only partly read sensor grids, camera degradation and fogging reduce accuracy, replacing the grid lowers accuracy without full answer following, and learned object vectors report motion direction more reliably than velocity.

- [CoMeT-VLA: Towards Compact Driving Decisions through Trajectory Feedback](https://arxiv.org/abs/2612.01352)
  - Haonan Zhang, Yipeng Zhu, Yuedong Fang, Chengyang Li, Xiaolong Wang
  - Publish Date: 2026.12.01
  - Task: Planning
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - CoMeT-VLA is an offline trajectory-feedback post-training framework that optimizes the upstream language policy while keeping the trajectory decoder frozen.
    - It evaluates multiple language candidates using trajectory-based rewards that jointly capture motion quality and maneuver–motion consistency, then optimizes the language policy with GRPO without explicitly penalizing response length.
    - On PAI, CoMeT-VLA reduces MeanADE by 9.9% compared to the Alpamayo base model; on AlpaSim, it improves the scene score from 0.456 to 0.485 and the pass rate from 50.1% to 59.2%, while trajectory feedback leads to Meta-only decisions and a 4.56× inference speedup over its w/o RL counterpart.

- [DriveEL: Learning to Drive from Experience](https://arxiv.org/abs/2612.01252)
  - Yuehao Song, Yueting Zhu, Kaicheng Zhang, Shaoyu Chen, Hao Gao, Hui Sun, Qian Zhang, Xinggang Wang
  - Publish Date: 2026.12.01
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveEL is the first experience learning framework for autonomous driving, extracting reusable driving principles from on-policy trajectories through an LLM-based experience extraction pipeline.
    - It uses a two-stage training strategy with experience-guided SFT and on-policy context distillation for experience internalization, iteratively alternating to progressively improve the policy.
    - Experiments on Senna-2, NAVSIM v2, and HUGSIM demonstrate superior planning performance across diverse evaluation settings.

- [DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video](https://arxiv.org/abs/2611.40972)
  - Yi Wang, Xin Zhao, Tian Meng, Rui Dai, Chi Zhang, Cui Tang, Bingzheng Liu, Fucheng Wang, Haopeng Zhang, Ruidong Ding, Yang Li, Kaikui Liu, Xiangxiang Chu
  - Publish Date: 2026.11.30
  - Code: [DriveStreamBench](https://github.com/AMAP-ML/DriveStreamBench)
  - Task: VQA
  - Summary：
    - DriveStreamBench is a driving and streaming video benchmark for evaluating whether vision-language models can continuously monitor a causal driving video stream and issue a calibrated alert when a user-specified condition is met.
    - It organizes the capability spectrum into four cognitive levels built from a shared pool of driving events, supporting level-wise capability profiling and gated evaluation.
    - The benchmark evaluates various vision-language models and DriveStream-SFT under a unified streaming protocol, finding that all evaluated models fall short of the required capability.

- [GWMDriveVLA: A Comprehensive Benchmark for Driving Vision-Language-Action Models](https://arxiv.org/abs/2611.40897)
  - Pinhan Fu, Xianda Guo, Qian Zhou, Ruijie Luo, Jian Liang, Yanlun Peng, Mang Ye
  - Publish Date: 2026.11.30
  - Code: [GWMDriveVLA](https://github.com/GWM-Drive-Research/GWMDriveVLA)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - GWMDriveVLA is a unified codebase and benchmark for driving Vision-Language-Action models that natively runs ten VLA families plus a world-action reference on NAVSIM, nuScenes, and Bench2Drive, reproducing reported results and evaluating all methods under a common image-corruption layer and protocol.
    - The analysis shows that ground-truth selection of the best sampled trajectory inflates PDMS by 0.90-1.34 points, clean accuracy does not predict robustness, and RL improves clean scores but has method-dependent robustness effects.
    - The paper introduces DriveBase+, a robust baseline that adapts an 8B VLM with corruption augmentation before standard GRPO, ranking first on NAVSIM navtest on clean inputs (91.27 PDMS) and under every primary corruption (90.78 mean PDMS).

- [DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City](https://arxiv.org/abs/2611.39889)
  - Jingjie Hu, Lei Li, Jiayi Su, Runmin Cong, Cong Zhang, Wencheng Han
  - Publish Date: 2026.11.29
  - Task: Planning
  - Summary：
    - DynaDrive-Bench evaluates LLM driving agents on LivingCity, a data-calibrated, minute-level simulator over real urban road networks with evolving traffic, crashes, parking and charger queues, energy, and user requests.
    - The benchmark scores each stressed bilingual day directly from execution against a same-day full-information reference, showing that static plans break down in execution and high completion can mask poor user experience.
    - The authors propose SimAct, a simulate-before-acting baseline that consistently improves performance.

- [InterScenes: A Multimodal Interaction-Evolution Dataset for VLA Evaluation and Safety Validation in Automated Driving](https://arxiv.org/abs/2611.38619)
  - Mengjie Tian, Xinrui Zhang, Peizhi Zhang, Guirong Zhuo, Zhuoren Li, Qixiang Zhang, Junpeng Huang, Haojie Feng, Lu Xiong
  - Publish Date: 2026.11.28
  - Project Page: [InterScenes](https://autonomous-dataset.github.io/InterScenes-project-page/)
  - Task: Planning
  - Summary：
    - InterScenes is a real-world multimodal interaction-evolution dataset for VLA evaluation and safety validation, representing traffic interactions as temporal processes with synchronized multi-view images, LiDAR point clouds, ego and surrounding-agent trajectories, and physically grounded interaction-evolution descriptions.
    - The dataset contains 1,190 interaction episodes spanning diverse road environments, traffic participants, and interaction types, including interactive takeovers, with 24.2% of episodes exhibiting a minimum time-to-conflict-point difference below 3 s.
    - A trajectory-enhanced vision-language model annotation pipeline generates the interaction-evolution descriptions, and cross-dataset evaluation shows that InterScenes challenges VLA-based trajectory planning while supporting simulation scenario generation and proving-ground deployment for ADS safety validation.

- [Patronus: A Hybrid-Modular Neuro-Symbolic Architecture for Agentic Driving in Long-Tail Scenarios](https://arxiv.org/abs/2611.38400)
  - Meghna Pal
  - Publish Date: 2026.11.28
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Patronus is a hybrid neuro-symbolic architecture with an online IRONMAN system and an offline Dr. STRANGE component for long-tail autonomous driving.
    - Online, IRONMAN combines deterministic planner and safety layer TONY with asynchronous VLA JARVIS, which selects only TONY-verified trajectories and uses an attentiveness monitor and escalation controller.
    - It runs closed-loop in CARLA with a 10B-parameter VLA on a single consumer GPU, and the audit motivates fixes and a Bench2Drive evaluation protocol.

- [Pisco Sour: Blending Distillation and Demonstrations for End-to-End Driving](https://arxiv.org/abs/2611.37909)
  - Daniel Dauner, Maximilian Igl, Peter Karkus, Kashyap Chitta, Lan Feng, Yuxiao Chen, Alexander Naumann, Jef Packer, Andreas Geiger, Boris Ivanovic, Marco Pavone
  - Publish Date: 2026.11.27
  - Task: End-to-End
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - Pisco Sour is a post-training recipe for end-to-end driving models that mixes on-policy distillation of a student policy from a privileged RL teacher (Pisco) with human demonstrations (Sour).
    - The teacher is trained with RL in lightweight simulations of bounding boxes and maps, while the sensor-simulator distillation uses about 700× fewer environment interactions than training the teacher; regularizing with human demonstrations reduces undesired behaviors inherited from the teacher's limited observation space and reward function.
    - In AlpaSim, Pisco Sour raises the distance driven per infraction from 1.7 to 3.1 km for a 68M-parameter TransFuser and from 0.9 to 5.6 km for the 10B-parameter vision-language-action model FlashDrive.

- [GLANCE-LT: Human Planning-Aware Modelling for Long-Term Pedestrian Crossing Prediction](https://arxiv.org/abs/2611.37512)
  - Leonardo Vinkestijn, Shaodi You
  - Publish Date: 2026.11.27
  - Code: [GLANCE-LT](https://github.com/Leonardovink/GLANCE-LT-Human-Planning-Aware-Modelling-for-Long-Term-Pedestrian-Crossing-Prediction)
  - Task: Prediction
  - Summary：
    - GLANCE-LT is a prompt-based framework for long-term pedestrian crossing prediction (2+ seconds), addressing challenges beyond short-term anticipation by inferring pedestrians' underlying intentions and future plans.
    - It integrates vision-language models with geometric reasoning in a plug-and-play framework to reason over behavioral and contextual cues.
    - Extensive experiments across multiple benchmark datasets show state-of-the-art performance with large gains in long-term pedestrian crossing prediction.

- [ARGUS: Agentic Reasoning over Grounded, Unified Semantics for Autonomous Vehicle Networks](https://arxiv.org/abs/2611.36793)
  - Shavbo Salehi, Pedro Enrique Iturria-Rivera, Medhat Elsayed, Yigit Ozcan, Majid Bavand, Melike Erol-Kantarci
  - Publish Date: 2026.11.27
  - Task: Reasoning
  - Summary：
    - ARGUS is an agentic semantic communication framework for autonomous vehicle networks that integrates large language-based models with neuro-symbolic causal reasoning and adaptive semantic communication into a unified multi-agent architecture.
    - Each vehicle uses a vision-language model to transform multimodal sensory observations into compact semantic representations, while an edge-based LLM agent performs semantic reasoning across vehicles and orchestrates cooperative decision-making.
    - ARGUS reduces average uplink bandwidth by 86%, raises the hazard-detection rate from 0.69 to 0.88, and achieves 6x higher detection throughput and the lowest end-to-end latency.

- [EmbedAnythingAV: Towards Omnimodal Embeddings for Autonomous Driving](https://arxiv.org/abs/2611.35159)
  - Philip Jacobson, Xin Ye, Jiaming Liu, Sungheon Park, Xinyue Wang, Zhen Li, Yimeng Zhang, Burhan Yaman
  - Publish Date: 2026.11.25
  - Project Page: [EmbedAnythingAV](https://jacobson15p.github.io/embedanythingav/)
  - Task: Perception
  - Summary：
    - EmbedAnythingAV extends a general-purpose embedding model to autonomous driving sensor modalities, including LiDAR, radar, and ego trajectories.
    - The framework builds on Qwen3-VL-Embedding with dedicated LiDAR and radar processing streams and a template-based trajectory representation, and investigates supervised and video-mediated contrastive training strategies.
    - It constructs retrieval benchmarks from nuReasoning and CASCADE and demonstrates semantic retrieval of novel sensor modalities and improvement over a video-only baseline via late fusion.

- [HESTIA: Temporally Consistent 3D Annotation of Dense Urban Traffic with Vision Language Verification](https://arxiv.org/abs/2611.35146)
  - Zamiul Rashid, Mollah Md Saif, Hironmoy Roy Rudra, Debjoty Bhowmik, Md. Rafid Khan, Shahriar Hossain, Md Khalilur Rhaman, Md. Golam Rabiul Alam
  - Publish Date: 2026.11.25
  - Task: Detection
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - HESTIA is an annotation pipeline that uses camera-image object decisions, LiDAR placement, merged 2D detectors, SAM tracking, and a blind VLM verifier to produce temporally consistent 3D boxes.
    - The pipeline includes a lift, box refiner, temporal fusion, and yaw model trained on Waymo Open labels, and adds South Asian vehicle classes with a fine-tuned YOLO11x detector.
    - HESTIA pseudo labels reach 0.337 eight-class mAP on the nuScenes train split, improve tracking AMOTA from 0.340 to 0.365 on nuScenes val, and are released with DHAKA200 containing 200 Dhaka scenes in nuScenes format.

- [A Failure-Driven Data Flywheel for Post-Training Vision-Language-Action Models](https://arxiv.org/abs/2611.34698)
  - Yuhao Luo, Zihao Sheng, Zilin Huang, Zhengyang Wan, Boyue Wang, Ruolin Yang, Shuai Wang, Sikai Chen
  - Publish Date: 2026.11.25
  - Task: Planning
  - Summary：
    - Proposes a failure-driven data flywheel for post-training vision-language-action models that constructs target scenarios absent from available data by inserting task-relevant entities into reconstructed real-world scenes and evaluates the model against each behavioral requirement.
    - Uses failure rates to form a failure map across task conditions and difficulty levels, re-evaluated after each round to assign larger data generation quotas to conditions where the model still fails.
    - Instantiates the framework in autonomous driving for occluded-pedestrian emergence and stop-sign yielding, evaluating two VLA models and one non-VLA planner in simulation and on a real vehicle, with improved collision-free and stop-before-line rates.

- [FeaXDrive2: Body-Scene Spatial Grounding for Feasibility-Aware Generative Driving](https://arxiv.org/abs/2611.34658)
  - Bo Leng, Baoyun Wang, Wenxin Wen, Ming Liu, Weiqi Zhang, Ran Yu, Chongfeng Wei, Zhuoren Li, Lu Xiong
  - Publish Date: 2026.11.25
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - FeaXDrive2 is an end-to-end generative planning framework that improves vehicle-embodied spatial feasibility through body-scene spatial grounding using actual vehicle-body corners and dynamically updated visual sampling locations.
    - The method combines Rollout-Consistent Safety Fine-Tuning (RC-F) with planning-supervised VLM-Action Alignment to preserve reference behavior while supervising high-risk trajectories.
    - On NAVSIM, FeaXDrive2 reduces at-fault collisions by 36.5% and improves PDMS from 87.0 to 88.8; under NAVSIM v2, EPDMS increases from 86.5 to 88.3.

- [Commit2Drive: Perception-Grounded Language Decisions as Commitments for Trajectory Planning in Vision-Language-Action Driving Models](https://arxiv.org/abs/2611.34614)
  - Zikai Zhang, Hubert P. H. Shum, Toby P. Breckon
  - Publish Date: 2026.11.25
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Commit2Drive imposes language decisions as consistency constraints on trajectory planning, using a maneuver class with a continuous parameter grounded in perception facts.
    - It uses a Maneuver Bank, consistency losses, counterfactual execution training, and an automatic pipeline with rule-based functions and a Vision-Language Model to generate and refine language annotations.
    - With a 0.5B language model, it supports online closed-loop inference on a single consumer graphics card and achieves a 78.50 Driving Score and 55.91% Success Rate on Bench2Drive.

- [Off the Driven Path: Transferable Road Understanding in Driving VLAs](https://arxiv.org/abs/2611.33878)
  - Lena Wild, Christian Helten, Katie Z Luo, Jakob Thumm, Rafael Valencia, Patric Jensfelt, Marco Pavone
  - Publish Date: 2026.11.25
  - Task: VQA
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces Road-KSU, a framework that converts HD maps and actor annotations into a road-centric scene graph to derive road-focused question answering and reasoning targets plus map-based trajectory compliance metrics.
    - Uses geographically disjoint splits to evaluate output modality and place familiarity, finding that NAVSIM test samples are often near training samples and that planner scores on turns rise with training drives through test locations.
    - Shows that geographic diversity is key to transferable road knowledge: more drives through the same places improve unseen-road driving but not road question answering, while spreading data over more places improves road question answering with little driving performance change.

- [Greedy Decoding Hides Good Plans: Sample-and-Verify Planning for Vision-Language Driving Models](https://arxiv.org/abs/2611.33621)
  - Zhipeng Bao, Wenjie Zhao, Yiping Li, Haohua Que, Qianwen Li
  - Publish Date: 2026.11.25
  - Code: [sample-and-verify](https://github.com/hzxbzp/sample-and-verify)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - The paper shows that greedy decoding in vision-language driving planners can overlook better trajectories within the model's output distribution, with experiments on WOD-E2E and NAVSIM revealing a consistent gap between greedily decoded trajectories and the best sampled candidates.
    - It proposes Sample-and-Verify (SaV), which keeps the VLM planner frozen, samples multiple candidate trajectories, and uses a lightweight verifier trained from ground-truth futures to select the final trajectory based on kinematics, candidate-set agreement and likelihood, and ego-motion features.
    - On WOD-E2E, SaV reduces ADE and FDE by approximately 15% across three VLM planners, and on NAVSIM it reduces ADE@4s by 10-24%, showing that trajectory selection can improve displacement accuracy without additional planner training.

- [Benchmarking Evidence Sufficiency in Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2611.32964)
  - Nhat Ha Nguyen, Sudipta Chowdhury, Lokesh Das
  - Publish Date: 2026.11.24
  - Task: Reasoning
  - Summary：
    - Introduces DriveAnswer, a benchmark of 20,151 questions across seven reasoning families that evaluates whether vision-language models can determine when visual evidence is sufficient to support an answer.
    - Uses matched strong- and weak-evidence configurations that preserve scene facts and semantic answers while changing whether observations support answering, making abstention appropriate under weak evidence.
    - Shows that semantic correctness, evidence sufficiency, and grounding are distinct capabilities, with the strongest zero-shot baseline reaching 67.31% strong-evidence accuracy but only 21.55% on the joint answer-abstain and complete-grounding metric.

- [GeoVLDrive: Geometry-Grounded Vision-Language Reasoning for Autonomous Driving](https://arxiv.org/abs/2611.32510)
  - JiaHui Huang, Songyan Zhang, Hanbing Li, Hanchao Leng, Kuiyuan Yang, Guang Chen, Hangjun Ye, Chen Lv
  - Publish Date: 2026.11.24
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - GeoVLDrive is a geometry-grounded Vision-Language-Action framework for 3D spatiotemporal reasoning and planning, augmenting the vision-language backbone with multi-layer features from a 3D foundation model through gated cross-attention.
    - It uses a structured latent chain of thought to organize future scene geometry, key-agent motion, and meta-actions into ordered, separately supervised latent states, with an action expert generating and ranking trajectory proposals.
    - It introduces NAVSIM 3DQA and achieves 91.8 PDMS on NAVSIM v1, 90.9 EPDMS on NAVSIM v2, and 89.2% overall on NAVSIM 3DQA.

- [NativeDrive: Native Multimodal Foundations for Autonomous Driving](https://arxiv.org/abs/2611.32216)
  - Zehua Fan, Qi Jiang, Wei Li, Kai Tang, Yue Jiang, Yujian Li, Bailin Li, Feng Gao, Yan Wang, Kun Zhan
  - Publish Date: 2026.11.24
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - NativeDrive is a native encoder-free multimodal driving framework that adapts a unified understanding-and-generation backbone for policy learning, introducing a dense supervision task tailored to driving.
    - The Native Action Interface reuses the understanding expert's token-prediction interface for the discrete policy and adapts the generation expert for the continuous policy, while Driving Semantic Editing reuses the generation expert's editing capability for dense scene-structure supervision during training, with inference running only the selected planning policy.
    - NativeDrive achieves competitive planning performance among unified understanding-and-generation models on NAVSIM v1 and v2, with ablations validating its components' effectiveness.

- [XMind: Thinking Twice via Cross-Memory Reasoning for LLM-Based Autonomous Driving](https://arxiv.org/abs/2611.32209)
  - Zuyi Guo, Xianjie Dai, Lei Yang, Xiaocong Zhao, Jingguang Li, Kitae Jang, Heye Huang
  - Publish Date: 2026.11.24
  - Code: [XMind](https://github.com/xiangxiangliuwo/XMind)
  - Task: Reasoning
  - Summary：
    - XMind is a training-free framework that enables LLM-based autonomous driving to "Think Twice" through cross-memory reasoning, integrating working memory of recent traffic states with episodic memory of critical risk events.
    - The agent cross-checks its initial decision against retrieved historical experience and makes a second decision guided by retrieved evidence when a conflict arises; reliable episodic memory is built via counterfactual rollouts under perturbed traffic conditions and stored as structured risk capsules.
    - In closed-loop highway simulations XMind achieves success rates of 83.3-93.3%, exceeding the strong baseline by 6.6 percentage points on average, and shows lower decision risk on unseen real-world high-risk interactions in K-Risk.

- [VLG-Drive: Unifying Vision-Language and Geometric Priors for Autonomous Driving](https://arxiv.org/abs/2611.31952)
  - Junge Zhang, Jie Zhu, Yanqi Jia, Xiangyu Xu, Zixun Huang, Wenbin He, Xin Li, Jiachen Li, Liu Ren
  - Publish Date: 2026.11.24
  - Task: Planning
  - Summary：
    - VLG-Drive unifies frozen vision-language and geometric foundation models through a lightweight fusion interface and a planner trained from trajectory labels.
    - The interface fuses paired VLM and geometry features at each camera-grid cell via a geometry-anchored residual, and a command-conditioned planner predicts the ego trajectory.
    - It achieves 31.78 EPDMS on NavHard under perturbed initial states and 88.27 PDMS on NavTest from cameras alone, and outperforms compared planners in closed-loop HUGSIM scenarios.

- [Pruning Autonomous Driving VLAs: What to Preserve for Reasoning and Action](https://arxiv.org/abs/2611.31240)
  - Seongchan Kim, Soowon Son, Sangoh Kim, Hyunah Ko, Eunbeen Hong, Hyunkoo Lee, Sanghyun Lee, WonJun Moon, Kihong Kim, Dongyeon Son, Woongchan Nam, Seungryong Kim
  - Publish Date: 2026.11.23
  - Project Page: [MoOP](https://cvlab-kaist.github.io/MoOP)
  - Task: Reasoning
  - Summary：
    - MoOP is a structured pruning method for reasoning autonomous driving VLAs that combines Taylor importance ranks from reasoning and trajectory objectives for VLM pruning and aggregates stepwise importance to select a fixed subset of action-expert MLP channels.
    - At 24.0% total parameter reduction, VLM-only pruning with MoOP matches or slightly outperforms the strongest baselines in driving while retaining 94.0% of the dense model's LingoQA score; at 30.0% reduction, it degrades much less and is the only method whose reasoning does not collapse.
    - Removing 93.75% of expert MLP channels increases total parameter reduction to 39.4%, yielding a 1.37x end-to-end inference speedup and 36.6% lower peak memory than the dense model without post-pruning fine-tuning.

- [DriveDreamer-RSI: Recursive Self-Improvement of Driving Perception and Agentic Data Generation](https://arxiv.org/abs/2611.30671)
  - Dingyi Yao, Tingdong Yu, Guosheng Zhao, Chaojun Ni, Xiaofeng Wang, Jiming Mao, Guan Huang, Lihui Peng, Zheng Zhu
  - Publish Date: 2026.11.23
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - DriveDreamer-RSI is a framework for recursive self-improvement of driving perception and agentic data generation through feedback between perception learning and data construction.
    - It combines Gap-Guided Target Adaptation in an outer loop, vision-language agent scene editing in an inner loop, and Learning-Feedback-Driven Strategy Refinement across rounds.
    - On the nuScenes validation set, DriveDreamer-RSI surpasses the dataset-replay baseline by 4.09 mAP and 4.13 NDS points using approximately half the synthetic frames.

- [ROSE-Drive: Runtime Orchestration and System Evolution for Autonomous Driving](https://arxiv.org/abs/2611.30438)
  - Qihang Huang, Zhidong Wang, Zirui Li, YuJie Yan, Jingsong Liang, Shiyu Fang, Collister Chua, Zhan Chen, Chen Lv
  - Publish Date: 2026.11.23
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - ROSE-Drive is a model-agnostic framework that jointly orchestrates driving execution and computation by coordinating frozen driving models with driving skills, perception tools, and feedback controllers.
    - It uses a distilled vision-language model to propose driving tasks and scene relations, while shared physical state and persistent tasks support capability composition, task continuity, and adaptive scheduling.
    - Evaluations on Bench2Drive and Fail2Drive show accumulated capability and transfer, with driving score gains on Longest6 and over 71% of control steps skipping new model inference.

- [AgentMoT: An Agentic Mixture-of-Transformers for End-to-End Autonomous Driving](https://arxiv.org/abs/2611.30389)
  - Qihang Huang, Collister Chua, YuJie Yan, Shiyu Fang, Zhan Chen, Haoran Xu, Zirui Li, Chen Lv
  - Publish Date: 2026.11.23
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - AgentMoT introduces a Mixture-of-Transformers with built-in agent reasoning and system scheduling, combining agent, world, and action experts into three jointly trained pathways for direct-action, vision-language-action, and world-action computation.
    - A Router selects a native pathway while an agent expert supplies reasoning and selects skills, with execution feedback raising wake-up requests and a self-scheduler deciding whether to reconsider decisions, guided by a relative-capability principle.
    - It achieves state-of-the-art results on Bench2Drive v0.0.3 and v0.0.4 with 94.48/92.33 driving score and 85.45/82.73% success rate, and ablations show gains from closed-loop agent learning, two-view queries, and event-triggered wake-up.

- [Hidden Hazards: Placement-Controlled Camera Degradation and Training-Free Temporal Repair for Driving VLA Models](https://arxiv.org/abs/2611.38009)
  - Zikun Guo, Chongchong Song
  - Publish Date: 2026.11.23
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces a hazard-indexed camera-degradation benchmark for end-to-end driving that places glare or lens occlusion either over an annotated hazard or at a matched position away from it, alongside tunnel-exit overexposure, fog, and rain.
    - Experiments with three driving vision-language-action models on nuScenes show that concealing hazards alters plans, while matched-position degradation leaves plans unchanged; some models increase speed when hazards are concealed and show higher collision rates.
    - Proposes a training-free temporal reference fill that detects degraded regions relative to the last clean frame, refills small regions, and substitutes the reference for largely lost frames, reducing collision rates under degrading conditions.

- [SAGE-Drive: Benefit-Aware Adaptive Reasoning for Autonomous Driving Planning](https://arxiv.org/abs/2611.29947)
  - Donglei Rong, Wenbin Yao, Congcong Bai, Xi Gao, Qiaoqiao Ren, Sheng Jin, Cheng Xu
  - Publish Date: 2026.11.23
  - Task: Planning
  - Summary：
    - SAGE-Drive is a benefit-aware adaptive reasoning framework for autonomous driving planning that predicts the benefit of explicit reasoning, i.e., the reduction in planning error, using geometric features of the initial no-reasoning trajectory and multimodal scene information, invoking explicit reasoning only for the highest-predicted-benefit scenarios under a predefined reasoning budget.
    - Analysis of 1,497 paired driving scenarios shows explicit reasoning improves planning accuracy in 53.5% of cases but degrades it in 46.5%, yielding a near-zero average benefit and motivating selective reasoning.
    - With a 20% reasoning budget, SAGE-Drive achieves an average displacement error of 1.5191 m versus 1.5252 m for random selection, and at a 35% budget reaches 1.5148 m, close to the 1.5141 m obtained when reasoning is applied to every scenario.

- [Generating Safety-Critical Driving Scenarios from Role-Typed Signal Temporal Logic Specifications Drafted by Large Language Models](https://arxiv.org/abs/2611.29800)
  - Zifan Zeng, Qunli Zhang, Peng Wang, Shiming Liu, Feng Liu, Zheng Hu
  - Publish Date: 2026.11.22
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes representing each safety-critical driving scenario as a role-typed signal temporal logic specification, drafted by a large language model and accepted by a type checker.
    - Uses a compiler to derive an optimization that edits diffusion model samples with the smallest change satisfying the specification, while a monitor of the same specification decides acceptance.
    - On nuScenes and CommonRoad, produces valid scenarios at a higher rate than a weighted objective tuned per scenario type and shows that learned planners fail more often on generated scenarios, with fine-tuning reducing failure rates.

- [AlpaSafe: Risk-Aware Trajectory Selection for Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2611.28509)
  - Qiren Wang, Mingyu Guo, Weisong Shi
  - Publish Date: 2026.11.21
  - Task: Planning
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - AlpaSafe is a risk-aware trajectory selector that reuses the scene representation a frozen driving VLA computes while proposing its candidates, reading the last hidden token of the VLA's prompt prefill instead of relying on a purpose-trained scene or world model with inference-time rollouts.
    - A lightweight head trained on closed-loop simulation outcomes fuses this token with each candidate trajectory to predict a relative score and collision/offroad logits; a fixed rule removes candidates dominated on the two risk logits and selects the highest-scoring candidate among those remaining, adding neither rollouts nor VLA training.
    - On 525 AlpaSim scenes, AlpaSafe outperforms Alpamayo's default first-sample rule and uniform random selection in selected regret and top-1 agreement, reducing the collision-at-fault or offroad rate from 6.41% and 6.10% to 4.93%, with 1.7M parameters and 0.75 ms per decision.

- [Generalist Action Critic: Harnessing Frontier Models in Autonomous Driving](https://arxiv.org/abs/2611.27804)
  - Yun Yan, Shizhi Hu, Zhichao Li, Yang Guan, Shiqi Liu, Jiaxin Gao, Xiangteng Zhang, Wenbo Ding, Jiuhua Zhao, Hui Guo, Xintao Yan, Keqiang Li, Shengbo Eben Li
  - Publish Date: 2026.11.20
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Generalist Action Critic (GAC) is a zero-shot framework that combines frontier models' general-purpose reasoning with the planning competence of specialized driving models through an inference-time harness.
    - In GAC, specialized planners generate multiple candidate trajectories and make an initial selection, while a frozen frontier model acts as an action critic that assesses the selected trajectory against scene evidence and either retains it or reselects from available candidates.
    - On HUGSIM, GAC raises DrivoR's HD-Score to 43.2 and improves closed-loop driving safety across three planners, with relative HD-Score gains of up to 32.1%; on NAVSIM v1, it corrects up to 52.13% of eligible unsafe trajectory selections while introducing new failures in only 0.67% of originally high-quality selections.

- [Seeing Is Not Steering: Where Verifiable Reasoning Can Enter an End-to-End Driving Planner](https://arxiv.org/abs/2611.27638)
  - Gautam Kumar Jain, Atharva Mahindrakar, Shubham Phoolari, Ignacio Alvarez, Carsten Markgraf, Constanze Hungar, Christoph Lauer, Julian Staehler
  - Publish Date: 2026.11.20
  - Task: Planning
  - Summary：
    - Studies where verifiable scene reasoning can enter a frozen Drive-JEPA end-to-end planner, using a fine-tuned vision-language model to state scene facts.
    - A rule-based fact check rejects or shortens paths that contradict stated facts, gaining 2.4 EPDMS points on navhard, though the margin over a frame-only control remains statistically uncertain.
    - Exact map and annotation facts yield a 3.6-point margin

- [FastRoverVLA: Fast Vision-Language-Action Execution for Off-Road Autonomous Driving](https://arxiv.org/abs/2611.26242)
  - Changtao Zhao, Yingxue Guan, Li Wang, Shijie Zhao, Yuhang Zhang, Shengkai Zhang, Qing Wang, Ziying Song
  - Publish Date: 2026.11.19
  - Code: [FastRoverVLA](https://github.com/ADEPT-ORG/FastRoverVLA)
  - Task: Planning
  - Summary：
    - FastRoverVLA decouples visual plan generation from motion-conditioned execution, maintaining decoded plans between visual predictions without requiring backbone features or an additional learned driving policy.
    - It aligns a speed-curvature action buffer with measured motion, integrates the corrected remainder into a local trajectory, and uses a bounded refresh rule to set a short or long reuse budget based on plan roughness.
    - On ORAD-3D and RELLIS-3D, it reduces FDE by 18.0% and 36.7% at request rates of 6.0% and 4.8%, while reducing Qwen3-VL request-processing cost by factors of 16.6 and 20.8 under serial replay.

- [TuringPAI: A Foundation for On-Device Physical AI](https://arxiv.org/abs/2611.25474)
  - Qiman Wu, Hanlin Chen, Yuhua Wei, Mingyuan Wang, Shaman Tang, Minghao Li, Rui Xin, Xingye Liu, Zhichao Yang, Yiqi Yu, Hongyan Pei, Xiaowen Tian, YingYing Liu, Shiwen Liu, Jiahui Hu, Yizhao Wang, Yuheng Zhang, Anhua Liu, Yue He, Shuang Su, Da Zhu, Hua Zhou, Pengfei Diao, Haojie Yang, Weichao Huang, Hang Zhang, Honggou Yang, Xianming Liu
  - Publish Date: 2026.11.19
  - Task: End-to-End
  - Summary：
    - TuringPAI is a family of on-device Physical AI models comprising TuringPAI-VL for shared vision-language understanding, TuringPAI-Drive for autonomous driving, and TuringPAI-Embodied for robotic manipulation.
    - TuringPAI-VL is a 0.65B model built on HybridViT-MLQ with Multi-scale Latent Queries, supporting general multimodal understanding and geometric perception while providing a shared initialization for downstream VLA models.
    - TuringPAI-Drive generates trajectories

- [DRIFT: Detachable Reasoning for Runtime-Flexible and Efficient End-to-End Driving](https://arxiv.org/abs/2611.24719)
  - Emad Aghajanzadeh, Bethany Anne Wong, Leonhard Kunze, Moritz Thoma, Maximilian Forstenhäusler, Nael Fasfous, Manoj Rohit Vemparala, Pierpaolo Mori, Christos Anagnostopoulos, Daniel Mueller-Gritschneder, Ulf Schlichtmann
  - Publish Date: 2026.11.18
  - Project Page: [DRIFT](https://drift-e2e.github.io/)
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - DRIFT is an end-to-end autonomous driving framework that integrates a lightweight language model for visual question answering and action commentary by projecting intermediate driving representations into the language embedding space.
    - It introduces a runtime-flexible planning module trained on surrogate reasoning features distilled from the language model, allowing inference with either the language model or surrogate features while bypassing the language model when needed.
    - With 255M parameters, DRIFT reaches up to 97.03 Driving Score and 89.39% Success Rate on Bench2Drive and achieves competitive results on NAVSIM and AlpaSim at lower computational cost than existing VLM-based approaches.

- [Urban State Representation for Autonomous Mobility: A Survey of Multimodal Perception, Architectures, Datasets, and Benchmarks](https://arxiv.org/abs/2611.28129)
  - Binay Kumar Singh, Niels Da Vitoria Lobo
  - Publish Date: 2026.11.18
  - Code: [Awesome-Urban-State-Representation](https://github.com/binayksingh/Awesome-Urban-State-Representation)
  - Task: Perception
  - Summary：
    - Introduces the Urban State Representation (USR), a georeferenced, layered, time-varying, uncertainty-aware state that sensing platforms can write to and downstream tasks can read from.
    - Organizes sensing platforms, cross-view matching, fusion operators, 3D geometric foundation models, end-to-end and vision-language-action models, and generative world models in one taxonomy.
    - Compiles 26 urban datasets and simulators, provides a metric glossary and trend analysis, and proposes the USR-5 five-test protocol plus six open problems.

- [Teaching VLMs What to Say, Not How to Reason: Rethinking Counterfactual Reasoning in Autonomous Driving](https://arxiv.org/abs/2611.24376)
  - Hayeon Oh, Donghwan Lee
  - Publish Date: 2026.11.18
  - Project Page: [Project Page](https://ophd-hahao.github.io/projects/Rethink-CF/)
  - Task: Reasoning
  - Summary：
    - Examines whether counterfactual reasoning in VLM-based autonomous driving mitigates shortcut learning or merely shifts it from visual representations to linguistic patterns.
    - Finds that counterfactual reasoning shifts the action distribution toward more conservative behaviors while increasing uncertainty in reasoning and decision-making, and this effect persists under reinforcement fine-tuning.
    - Visual attention and causal intervention analyses suggest that counterfactual reasoning does not induce genuine causal reasoning grounded in visual evidence, but acts as a linguistic shortcut that teaches models what to say rather than how to reason.

- [TrajWAM: Trajectory-Conditioned Future Learning for Vision-Language Driving](https://arxiv.org/abs/2611.24192)
  - Xuerui Fang, Gulimila Kezierbieke, Chen Wangxing, Hui Li
  - Publish Date: 2026.11.18
  - Code: [TrajWAM](https://github.com/FangWD520/TrajWAM)
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - TrajWAM is a trajectory-conditioned World Action Model that improves vision-language driving through auxiliary bird's-eye-view future learning.
    - An ego-trajectory query conditions DINOv3-aligned BEV predictions from shared planner representations, combining factual reconstruction under the executed trajectory with one-sided feature separation under an unlabeled perturbed trajectory.
    - Native inference directly generates waypoints and bypasses the auxiliary future-prediction branch; on all 220 Bench2Drive routes, TrajWAM achieves 91.53 Driving Score and 75.45% Success Rate.

- [Learning Agent-Centric Vision-Language-Action World Models for Autonomous Driving](https://arxiv.org/abs/2611.22880)
  - Guoqing Wang, Pin Tang, Xiangxuan Ren, Chao Ma
  - Publish Date: 2026.11.17
  - Task: Planning
  - Summary：
    - Introduces AgentWorld, an agent-centric VLA world model that uses discrete agent tokens jointly for reasoning and trajectory planning.
    - Dynamically grounds each token to a surrounding agent with state information such as semantic identity, 3D geometry, motion, and interaction context.
    - Learns these tokens through explicit geometric grounding, reasoning-oriented supervised fine-tuning, and agent-oriented reinforcement learning, improving planning in open-loop and closed-loop experiments.

- [STA: A Split Temporal Adversary Method for Evaluating Robustness of Multimodal RL-based Driving Policies](https://arxiv.org/abs/2611.20765)
  - Shenghao Xiong, Xiaolin Chang
  - Publish Date: 2026.11.16
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - STA formulates multimodal temporal attacks as a unified decision process that jointly optimizes attack timing and modality selection under realistic policy-aware and budget-constrained settings.
    - STA introduces a unified multimodal temporal perturbation mechanism using historical states and a split multimodal adversarial decision mechanism that leverages the victim policy's clean actions to identify sensitive decision patterns.
    - Experiments in CARLA show that STA more than doubles the collision rate of the strongest baseline against PPO while using 17.8% fewer attack attempts, and it generalizes to a VLM-based driving policy.

- [Competent Autonomous Driving Through Fine Tuning Vision Language Action Models with Symbolic Traffic Rules](https://arxiv.org/abs/2611.20648)
  - Barkin Dagda, Vinal Asodia, Iman Sharifi, Peng Wei, Saber Fallah
  - Publish Date: 2026.11.16
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Presents a rule-guided Vision-Language-Action framework that incorporates symbolic traffic-rule feedback into policy optimisation for autonomous driving.
    - Formalises selected UK Highway Code provisions as executable first-order logic rules using PyReason, covering speed adaptation, following distance, and road-user priority.
    - Combines supervised fine-tuning on expert demonstrations with reinforcement learning using a reward that encourages encoded-rule compliance and penalises deviations from expert actions; offline CARLA evaluation improves action prediction accuracy and rule compliance, with the best variant raising overall rule pass rate from 92.9% to 97.6%.

- [Instructions Before Actions: Prospective and Retrospective Language Supervision for Driving Vision-Language-Action Data](https://arxiv.org/abs/2611.20631)
  - Angel Martinez-Sanchez, Ross Greer
  - Publish Date: 2026.11.16
  - Task: Planning
  - Summary：
    - Develops ADVLAT-Engine to synchronize spoken instructions, road-scene video, and vehicle trajectories, distinguishing prospective instructions issued before an action from retrospective labels written after observing it.
    - Compares three navigation apps on 48 replayed routes and evaluates four open driving VLAs, finding fine-tuning reduces passenger-drive trajectory error by 23-59% while counterfactual instructions reveal stronger responsiveness at real intersections.
    - Separates maneuver prediction from instruction-following and establishes a framework for comparing prospective and retrospective supervision for driving VLA models.

- [Vision-Language Truck Driving Advisories Grounded in Provincial Rules and Forecast Risks](https://arxiv.org/abs/2611.28079)
  - Xintong Jiang, Shucheng Huang, Qiaoxuan Zhang, Jincheng Xu, Yukun Lu
  - Publish Date: 2026.11.16
  - Task: Planning
  - Summary：
    - Proposes a data generation and distillation framework integrating structured scene understanding, risk forecasting, and traffic-rule retrieval to generate truck driving decisions and natural-language advisories with consistency checks.
    - Uses an 8B teacher to create records and distills a 3B-parameter student model for onboard deployment.
    - Introduces a dashcam dataset covering four Canadian provinces and reports 94.6% consistency, 26.2% early risk announcement, and 97.7% advisory conformity to provincial traffic rules.

- [ReactBench-AD: Do Driving VLAs and World-Action Models React to Imminent Hazards in Their Path?](https://arxiv.org/abs/2611.20011)
  - Nikos Theodoridis, Reenu Mohandas, Sushil Sharma, Ciarán Hogan, Ganesh Sistu, Anthony Scanlan, Tim Brophy, Ciarán Eising
  - Publish Date: 2026.11.15
  - Task: Planning
  - Datasets: [NVIDIA PhysicalAI](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces ReactBench-AD, a benchmark measuring how driving models react to objects appearing in the ego vehicle's path using real NAVSIM and PhysicalAI-Autonomous-Vehicles scenes.
    - Composites a crossing pedestrian, standing pedestrian, or stationary car consistently across all camera views and history frames to form pixel-level counterfactual pairs.
    - Finds that four VLAs and two WAMs react weakly, while short fine-tuning of ReCogDrive on edited scenes substantially improves hard braking for imminent hazards.

- [Do VLMs Really Look at the Road? A Diagnostic Evaluation for Autonomous Driving](https://arxiv.org/abs/2611.19184)
  - Shankar Gangisetty, Muskan Singh, C V Jawahar
  - Publish Date: 2026.11.14
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [BDD100K](https://bdd-data.berkeley.edu/)
  - Summary：
    - Introduces a diagnostic evaluation framework that probes whether VLMs base safety-critical driving decisions on visual evidence or rely on language priors, answer biases, and dataset regularities.
    - Evaluates open-source general, driving, and spatial-reasoning VLMs across Adverse Weather and Junctions & Intersections tasks, with a nuScenes spatial reasoning extension and four diagnostic protocols.
    - Finds that competitive overall accuracy conceals systematic failure modes, including affirmation bias, limited sensitivity to counterfactual scene changes, near-chance performance on negated questions, and confident driving decisions without visual input.

- [SuperGlance: Driving at a Glance with a Vision-Language Model](https://arxiv.org/abs/2611.19138)
  - Jieyuan Pei, Xin Yan, Mingwei Xu, Haiyi Zhang, Siyu Zou, Zhangyi Hu, Zhuoxuan Li, Yuguang Yang, Rongjunchen Zhang, Cheng Chi, Hui Xiong, Yan Wang
  - Publish Date: 2026.11.14
  - Project Page: [SuperGlance](https://guobapei.github.io/SuperGlance/)
  - Code: [SuperGlance](https://github.com/GuobaPei/SuperGlance)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - SuperGlance reads a decoder-only VLM's hidden state to turn it into an encoder-style driving policy that scores a fixed set of 5,273 candidate trajectories.
    - It uses offline-computed rewards for reward-weighted supervised targets and reinforcement learning, while multiple-choice training preserves the VLM's visual question-answering abilities.
    - It plans in 84 ms of GPU time, six times faster than Qwen-Drive-1.0, and performs at least as well on NAVSIM, PAI-AV, and WOD-E2E.

- [Evaluating Video LLMs' Understanding of Corner Cases in Autonomous Driving](https://arxiv.org/abs/2611.16767)
  - Gabriel Manalu, Minh Son Hoang, Hyeontaek Hwang, Jaesung Lee, Hyojin Choi, Tran Tuan Phong, Seon Kwon Kim, Saad Wazir, Daeyoung Kim
  - Publish Date: 2026.11.12
  - Task: VQA
  - Summary：
    - Introduces DashBench, a benchmark for evaluating Video LLMs on safety-critical driving corner cases using 1,709 carefully curated driving videos across collision-related and rare non-collision scenarios.
    - Evaluates 25 Video LLMs with extensive prompts and open-ended question answering, revealing that all evaluated models perform substantially below the threshold required for safety-critical driving applications.
    - Diagnoses common failures such as misjudging or missing dangerous events and hallucinating non-existent agents or actions in natural language explanations.

- [From Foundation VLM to Versatile Driving VLM: A Triplet Incremental Training Approach](https://arxiv.org/abs/2611.16727)
  - Shengtao Wu, Zichao Dong, Weixuan Qiao, Xiaolu Liu, Xin Zhan, Junbo Chen, Jianke Zhu
  - Publish Date: 2026.11.12
  - Task: End-to-End
  - Summary：
    - Presents the Triplet Incremental Training Framework, a non-intrusive paradigm that instills 3D geometric awareness into a general VLM backbone while preserving its open-world capabilities.
    - Uses automatically constructed (image, depth, QA pair) triplets with a tri-stream pipeline combining an unfrozen primary VLM, an auxiliary depth stream for geometric constraints, and a frozen twin VLM with logit-level KL distillation; the depth branch is discarded at deployment for zero inference overhead.
    - Evaluates across four benchmarks covering 3D spatial perception, driving-oriented language reasoning, end-to-end planning, and general multimodal understanding, outperforming state-of-the-art driving VLMs while retaining general reasoning capabilities.

- [CARE-Drive: Coupled Alternating Refinement for Ego-trajectories](https://arxiv.org/abs/2611.15360)
  - Xiao Ma, Yijun Chen, Zhiquan Hu, Jicheng Zhao, Ran Ji, Yuming Li, Chuang Dai
  - Publish Date: 2026.11.11
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CARE-Drive decomposes trajectory refinement into waypoint residual correction and position-conditioned heading generation using specialized position and heading experts.
    - The backbone provides predictive representations and a base trajectory through imitation learning and a future-token auxiliary task, while the frozen-backbone experts are optimized alternately with supervised initialization and reinforcement fine-tuning.
    - On NAVSIM v1, CARE-Drive achieves 88.8 PDMS, improving by 2.4 points over unrefined base trajectories, with ablations supporting the specialized experts and staged training.

- [Towards Robust Vision-Language Reasoning: A Multi-Stage Optimization Pipeline with Masked Diffusion Model](https://arxiv.org/abs/2611.15238)
  - Shunming Liu, Huaxiao Liu, Yajing Sun, Pei Huang
  - Publish Date: 2026.11.11
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes a multi-stage optimization pipeline for discrete diffusion vision-language model architectures without auxiliary action experts or specialized mixture-of-experts Transformers, spanning post-training and inference.
    - Optimizes planning-input representations during supervised fine-tuning to suppress hallucinations, introduces metric-guided diversity filtering during reinforcement learning, and proposes Dynamic Autonomous Driving Decoding at inference time.
    - Develops Masked Diffusion Drive (MD-Drive), reporting a 29.7% performance improvement over the unoptimized model and better performance than autoregressive VLM baselines with the same architecture on NAVSIM, nuScenes, and DriveCoT.

- [Can MLLMs Reason over Surround-View Driving Videos? A Multi-View Autonomous Driving QA Benchmark](https://arxiv.org/abs/2611.15225)
  - Shunming Liu, Jianyi Peng, Cheng Li, Lu Hou, Pei Huang, Yajing Sun, Huaxiao Liu
  - Publish Date: 2026.11.11
  - Task: VQA
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - MVDriveBench is a high-information-density surround-view video QA benchmark for autonomous driving, featuring synchronized multi-view inputs, spatio-temporal understanding, and reasoning-chain-oriented evaluation.
    - The benchmark defines 12 categories of QA tasks spanning the full reasoning pipeline from low-level visual perception to high-level driving decision-making, enabling systematic evaluation of MLLMs in complex driving environments.
    - Evaluation of 23 open-source, closed-source, and expert MLLMs shows insufficient surround-view spatio-temporal reasoning, and closed-loop evaluations in AlpaSim reveal a correlation between such reasoning ability and closed-loop driving performance.

- [AutoVLA-D: Learn a Trajectory-Geometric Condition from Reasoning for Autonomous Driving VLA](https://arxiv.org/abs/2611.12382)
  - Yuguang Yang, Zhewen Tan, Canyu Chen, Linlin Yang, Cheng Chi, Chunyang Liu, Kehua Sheng, Jinyu Yang, Baochang Zhan, Bo Zhang, Yan Wang, Xianbin Cao
  - Publish Date: 2026.11.09
  - Code: [AutoVLA-D](https://github.com/ShivaTeam/AutoVLA-D)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - AutoVLA-D introduces TrajCond, a discrete trajectory-geometric condition for VLA planning, represented as a 1D-Brohan differential action trajectory.
    - It uses a two-stage training framework and simultaneously autoregressively generates discrete and numeric trajectories before final continuous trajectory prediction.
    - Experiments on NAVSIM navtest, nuScenes, and NeuroNCAP show discrete trajectories are weaker as direct outputs but more effective as TrajCond, improving final continuous trajectory prediction across closed-loop and open-loop driving benchmarks.

- [DeltaForge: A Post-hoc Mixture-of-Experts VLA for Multi-Domain Autonomous Driving](https://arxiv.org/abs/2611.11856)
  - Bingzhang Wang, Mo Poorsartep, Yasaman Esfandiari
  - Publish Date: 2026.11.09
  - Task: End-to-End
  - Summary：
    - DeltaForge is a post-hoc mixture-of-experts VLA for multi-domain autonomous driving that consolidates N independently finetuned per-domain models into a single multi-domain model from their weights and a small proxy set.
    - It uses SVD to decompose weight updates into a shared part and tiny domain-specific parts, then trains cooperating clip-level blind routers over VLM reasoning experts and flow-matching dynamics experts.
    - Across six diverse driving domains, DeltaForge approaches per-domain expert accuracy, surpasses merging, routing, centralized, and federated baselines near single-model cost, and can add new domains by projecting their weight updates onto the shared basis without end-to-end retraining.

- [DriveFoundry: Co-Evolving Data and Model for Efficient Closed-Loop Iteration in Autonomous Driving](https://arxiv.org/abs/2611.11532)
  - Ziyang Yao, Yuncheng Jiang, Fang Li, Haochen Liu, Shaoqing Xu, Wen Zhang, Xiangyang Chu, Zibin Guo, Jiale Hou, Chuang Wan, Jia Hua, Gengzhao Xiang, Xiaoran Luo, Chong He, Yuechen Luo, Junzhe Wang, Zhiyu Sun, Jun Zhang, Wei Li, Lei Li, Hongwei Xie, Bing Wang, Yuannan Shen, Jianwei Cui, Guang Chen, Hangjun Ye, Jingwei Zhao
  - Publish Date: 2026.11.08
  - Project Page: [Xiaomi-Drive-o1](https://Xiaomi-EV.github.io/Xiaomi-Drive-o1)
  - Task: Planning
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - DriveFoundry is a closed-loop framework that couples structured causal data refinement with adaptive inference to improve iteration efficiency under data and computation budgets.
    - Its Data Engine builds traceable scene-candidate records with counterfactual annotations and uses verified model failures to guide VLM-assisted annotation and expert correction.
    - Xiaomi-Drive-o1 unifies Perception, Causation, Action, World, and Value in a shared vision-language backbone, with adaptive inference matching full reasoning performance using only 28% of tokens.

- [Locating and Repairing Domain Shift in VLM Trajectory Planning](https://arxiv.org/abs/2611.10720)
  - Zhihong Cui, Hengyu Liu, Michael Alexander Riegler, Guandong Xu, Amir Taherkordi, Tor Skeie
  - Publish Date: 2026.11.07
  - Code: [MoLaRx](https://github.com/ZhihongCui/MoLaRx)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Argoverse](https://www.argoverse.org/)
  - Summary：
    - Challenges the view of cross-city domain shift in VLM trajectory planners as a single quantity, showing via activation patching that shift is structured along modality and layer axes.
    - Introduces MoLaRx, a locate-then-repair framework using Causal Importance Score to estimate a modality-layer shift tensor and CIS-Guided Selective Repair to apply matched operators per zone.
    - Evaluates on LFM2-VL-1.6B, Qwen2-VL-2B, and PaliGemma2-3B across nuScenes and Argoverse 2, reporting the lowest cross-city trajectory-error gap among adaptation methods with 50-60% fewer trainable parameters and lower inference latency.

- [Sharing the Road: LLM-Based Bargaining in Mixed-Autonomy Traffic](https://arxiv.org/abs/2611.09004)
  - Lingxiao Zhou, Di Chen, Jia Li
  - Publish Date: 2026.11.06
  - Task: Reasoning
  - Summary：
    - Develops a bargaining framework based on large language models for mixed-autonomy traffic, where autonomous and human-driven vehicle agents negotiate road-space allocations under heterogeneous objectives and private information.
    - Examines bargaining behavior, coordination, and resource utilization through controlled experiments varying traffic composition, agent objectives, and traffic-domain knowledge.
    - Shows that negotiated allocations respond to relative traffic density without strict proportional sharing, while fairness-oriented objectives improve agreement rates but do not necessarily yield equally high road-space utilization.

- [WAM-Sim0.1: World Anchored Memory Meets Online RL for Consistent and Realistic Driving Simulation](https://arxiv.org/abs/2611.07939)
  - Jiahao Cui, Jiaye Li, Wenhao Zhang, Yaoyi Li, Shan Luan, Quanhui Tang, Jianhua Han, Lin Cheng, Hang Xu, Siyu Zhu
  - Publish Date: 2026.11.05
  - Project Page: [WAM-Sim](https://fudan-generative-vision.github.io/WAM-Sim)
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - WAM-Sim is a driving world model anchored by persistent hierarchical memory to address structural drift, identity drift, and quality decay over long rollouts.
    - It uses online flow-matching reinforcement learning with hierarchy-aligned visual rewards and a vision-language model physical judge to improve visual fidelity and physical plausibility.
    - On nuScenes, it achieves strong generation and perception metrics and mitigates structural and identity drift over minute-scale rollouts.

- [Action-Conditioned VLM Monitoring for Autonomous Vehicle Semantic Anomalies](https://arxiv.org/abs/2611.07540)
  - Daniel Adejumo, Omkar Ankalkope, Kunal Runwal, Aliasghar Arab
  - Publish Date: 2026.11.05
  - Task: Reasoning
  - Summary：
    - Studies action-conditioned monitoring of autonomous-vehicle behavior in semantically unusual driving scenes by comparing a VLM-predicted scene-required action with the realized ego-motion trajectory under an explicit compatibility rule.
    - Contributes a six-field taxonomy of 112 paired scenarios spanning both failure polarities, including 42 derived from documented incidents, and a generated video corpus with estimated trajectories.
    - An exploratory two-stage monitor on 235 clips from 15 scenario families achieves 83.0% accuracy and anomaly recall 0.773 with a fixed T-2.5 s window, versus 74.5% and 0.536 for a single-stage video-only baseline, with specificity 0.880 versus 0.928.

- [Bug2Scenario: Root-Cause-Preserving Test Scenario Amplification for Autonomous Driving Software](https://arxiv.org/abs/2611.06229)
  - Yuchen Cao, Zhenyu Mao, Jacky Wai Keung, Yifei Wang, Yihan Liao, Jingyu Zhang
  - Publish Date: 2026.11.04
  - Code: [Bug2Scenario](https://github.com/YgcCoder/Bug2Sce)
  - Task: Reasoning
  - Summary：
    - Bug2Scenario is a root-cause-guided post-fuzzing framework that extracts root-cause patterns from scenario data, traces, and oracle evidence to convert autonomous driving system failures into reusable regression scenarios.
    - It uses an LLM to propose semantic variations over actors, missions, routes, and weather, while deterministic rules construct DriveFuzz-compatible scenarios and execution evidence plus manual review assess preservation.
    - Under matched seeds, six LLM backbones, candidate budget, and execution pipeline, it improves strict preservation by 6.7 percentage points and boundary-inclusive preservation by 10.6 points, with feedback and seed-level stopping helping avoid further API calls and simulator runs.

- [DSRS: Teaching MLLMs to Perceive, Reason, and Segment in Complex Driving Scenes](https://arxiv.org/abs/2611.06160)
  - Sicen Guo, Zhengfei Song, Kuanhsun Chen, Xu Huang, Ping Zhong, Wei Ye, Shaoyi Du, Rui Fan
  - Publish Date: 2026.11.04
  - Task: Reasoning
  - Summary：
    - Introduces driving scene reasoning segmentation (DSRS), a scene-specific task requiring models to interpret implicit instructions, infer spatial relations, detect potential risks, handle challenging conditions, and comprehend traffic rules to generate accurate segmentation masks.
    - Establishes a benchmark dataset for DSRS and proposes DSRS-Net, which infuses geometric features for deeper reasoning segmentation without compromising the original multimodal fusion mechanism.
    - Demonstrates superior performance in driving scene reasoning segmentation and other language-driven segmentation tasks across various public datasets.

- [MotoVerse: A Benchmark for Predictive Perception of Motorized Two-Wheelers in Dense Unstructured Traffic](https://arxiv.org/abs/2611.06007)
  - Varun A. Paturkar, Shankar Gangisetty, C. V. Jawahar
  - Publish Date: 2026.11.04
  - Code: [MotoVerse](https://github.com/VarunIIITH/MotoVerse)
  - Task: Prediction
  - Datasets: [MotoVerse](https://github.com/VarunIIITH/MotoVerse)
  - Summary：
    - MotoVerse is a benchmark for predictive perception from the ego-centric perspective of motorized two-wheelers in dense, unstructured traffic.
    - It contains 949 maneuver clips and trajectory annotations for over 31,000 surrounding road agents, including more than 16,000 MTWs, supporting Ego-Rider Maneuver Anticipation and Traffic Agent Trajectory Prediction.
    - The benchmark evaluates conventional prediction models, general-purpose and driving-specific VLMs, and vision-language-action models, with a challenge taxonomy covering dynamic ego-motion, weak traffic structure, and contextual occlusion.

- [Jev with Foresight: Safe Language-Guided Autonomous Driving via a Language World Model](https://arxiv.org/abs/2611.05448)
  - Yansong Qu, Jiancong Chen, Samuel Labi
  - Publish Date: 2026.11.03
  - Project Page: [Jev-AD](https://ys-qu.github.io/jev-ad-website)
  - Task: Planning
  - Summary：
    - Jev-AD pairs Jev, a typed decision model that answers predefined questions with probabilities, with a language world model that predicts nearby vehicle motion over the next two seconds for candidate actions.
    - The world model's predictions are turned into foreseen consequences that Jev compares for safe language-guided driving decisions.
    - In simulated highway merging and replayed NGSIM episodes, foresight reduces collision rates from 26.0% to 2.4% and from 48.2% to 2.8%, respectively, and Jev-AD achieves passenger intent in 93% of free-form command trials.

- [Should the Action Expert Train the VLM? Action-Token Supervision and Gradient Routing in Mixture-of-Transformer VLAs](https://arxiv.org/abs/2611.05249)
  - Asher James Hancock, Boyi Li, Yuxiao Chen, Shuhan Tan, Wenhao Ding, Thomas Tian, Yan Wang, Boris Ivanovic, Marco Pavone
  - Publish Date: 2026.11.03
  - Task: End-to-End
  - Summary：
    - Disentangles two signals that make VLM key-value representations useful for a flow-matching action expert in VLA models: gradients backpropagated from the expert's loss (coupling) versus supervision on discrete action tokens, evaluated in autonomous driving and manipulation.
    - In open-loop driving, gradient insulation is competitive with coupling when action tokens are supervised, but without action-token supervision coupling reduces trajectory-prediction error by roughly 25%.
    - When both components are trained jointly from the outset, coupling improves closed-loop driving route progress by approximately 17% with action-token supervision and 40% without it, and similarly improves robot manipulation, challenging insulation as a default VLA training recipe.

- [Scene-Adaptive Readout and Decoding in Diffusion Driving VLAs](https://arxiv.org/abs/2611.02076)
  - Seungjun Yu, Jiho Choi, Inha Kang, Hojun Choi, Seungwook Kim, Hyunjung Shim
  - Publish Date: 2026.11.01
  - Code: [SARD](https://github.com/sjyu001/SARD)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes a scene-adaptive readout and decoding framework for diffusion driving vision-language-action models, motivated by a depth-decoding dissociation and scene-dependent readout preferences.
    - Uses a scene-conditioned readout MoE to combine trajectory predictions from layer-specific late-layer representations after one backbone sweep, with adaptive decoding only when required by the scene.
    - Improves validation RFS by up to 0.56, achieves up to 6.0× end-to-end speedup on Waymo E2E, and consistently reduces trajectory error on nuScenes.

- [Safety4DM: A Vision-Language Framework for Risk-Aware Dynamic Maps in Vehicle-Road-Cloud Collaborative Driving](https://arxiv.org/abs/2611.01996)
  - Zhengshu Zhou, Shaoyu Wang, Lu Tao, Xinhui Hu, Jiaqi Gu, Tingting Zhao
  - Publish Date: 2026.11.01
  - Task: Perception
  - Summary：
    - Safety4DM is a safety-oriented language system for vehicle-road-cloud dynamic maps, with the RoadRisk dataset covering four road condition types and four risk levels.
    - It fine-tunes a vision-language model for road safety risk perception and introduces Safety-aware Step-wise Prompting (SafeStep) as a natural language query interface.
    - Experiments show compact Qwen3-VL-4B reaches 89.83% risk perception accuracy, while SafeStep achieves over 93% natural language query accuracy with medium and large models across five families.

- [Fewer Tokens, More Answers: Verifiable-Reward Tuning of an Ornith-Style VLM for Multi-View Driving QA](https://arxiv.org/abs/2611.00833)
  - T N Rickesh, Pranav Vinodh, Sowmya Kamath S
  - Publish Date: 2026.10.31
  - Task: VQA
  - Summary：
    - GRPO tuning of an Ornith-style VLM for multi-view driving QA on a 400-question development screen with a 256-token cap raises answer extraction from 78.25% to 90.25% and accuracy from 55.50% to 63.75%.
    - Of 39 wrong-to-correct transitions, 33 begin with unextractable base responses, and the base's 87 unextractable responses all reach the token cap; checkpoint-verified reconstruction at 512 tokens gives +0.75 percentage points versus +8.25 at 256 tokens.
    - A recovery-enabled pipeline on the full 2,511-question development set reduces mean generated tokens from 108.6 to 47.1 while the paired accuracy interval includes zero gain, with results framed as adaptation of answer delivery under finite budgets and explicit provenance limits.

- [Answer Correction with Verifiable Rewards: A Gemma-Family Study of Multi-View Driving QA](https://arxiv.org/abs/2611.00828)
  - T N Rickesh, Pranav Vinodh, Sowmya Kamath S
  - Publish Date: 2026.10.31
  - Task: VQA
  - Summary：
    - Investigates whether post-training gains on multi-camera driving question answering reflect changed selected answers or improved answer extraction, using archived, task-linked WaymoQA evaluations across the Gemma model family.
    - A matched-harness Gemma-4-12B base/GRPO pair raises accuracy from 73.78% to 75.43% (+1.65 pp, scene-cluster bootstrap interval [+0.84, +2.41]), with 215 improvements and 124 regressions, almost all improvements starting from extractable but incorrect base answers.
    - Category counts expose a safety asymmetry in which routine perception gains (+5.93 pp) mask a safety-critical hazard prediction regression (-1.82 pp), showing that unweighted outcome rewards can trade off rare edge cases for aggregate accuracy; a separate archived Gemma-31B thinking comparison yields no detected average improvement.

- [STEER: Route-Aware Adaptive Reasoning for Autonomous Driving](https://arxiv.org/abs/2611.00718)
  - Yangang Zou, Pei Liu, Nan Song, Bozhou Zhang, Mingyu Guo, Jun Ma, Jiankang Deng, Xiatian Zhu, Li Zhang
  - Publish Date: 2026.10.31
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - STEER addresses over-reasoning in vision-language-action models for end-to-end autonomous driving by mitigating excessive chain-of-thought invocation without requiring scene-difficulty annotations.
    - It introduces routing uncertainty-aware rollout to align routing diversity with model uncertainty and cross-route advantage credit assignment to reinforce optimal routing decisions using environmental rewards.
    - Experiments on NAVSIM v1/v2 show competitive planning quality and inference-efficiency Pareto performance against state-of-the-art methods.

- [Understanding LLM-Based Bargaining of Driving Agents in Mixed-Autonomy Traffic](https://arxiv.org/abs/2610.41239)
  - Lingxiao Zhou, Di Chen, Jia Li
  - Publish Date: 2026.10.30
  - Task: Reasoning
  - Summary：
    - Develops a framework for characterizing and understanding LLM-based population-level bargaining of shared road space between autonomous vehicle (AV) and human-driven vehicle (HV) agents in mixed-autonomy traffic, using controlled experiments that vary traffic density, agent objectives, and traffic-domain knowledge.
    - Introduces a behavioral taxonomy that jointly characterizes numerical bidding actions and communicative attitudes, and examines inter-agent bargaining dynamics plus private-to-public behavioral transformation.
    - Finds distinct interaction patterns associated with agreement and breakdown, including greater constructive reciprocity in agreement trials and more frequent conflict escalation in breakdown trials, and shows that private and public communicative attitudes often differ even when numerical bids remain unchanged.

- [How Much Should a VLA Trust Its Reasoning? Step-Level Guidance as a Measured Action-Value Function](https://arxiv.org/abs/2610.40002)
  - Dabin Seo, Eunhyek Joa
  - Publish Date: 2026.10.29
  - Task: Planning
  - Datasets: [AlpaSim](https://github.com/NVlabs/alpasim)
  - Summary：
    - CoC-CFG applies classifier-free guidance between the policy's context and the same context without the reasoning span, with one weight per Euler step controlling how strongly reasoning steers action decoding.
    - The choice of guidance weight is treated as a Markov decision process with measured action values; Q-adaptive guidance fits these values with small critics and improves the controller conservatively.
    - The method outperforms fixed weights and online RL in Alpasim and Waymo evaluations, and achieves state-of-the-art rater feedback on the hidden test set with a frozen Alpamayo 1.5 model.

- [RSKD: Grounding Semantic Consistency in Driving VLMs via Distillation](https://arxiv.org/abs/2610.34689)
  - Chuchu Xie, Yang Zhong, Kangan Qian, Hao Ye, Kun Jiang, Diange Yang
  - Publish Date: 2026.10.26
  - Task: VQA
  - Summary：
    - RSKD is a semantic-consistency-guided knowledge distillation framework for driving VLMs that routes supervision according to answer-phrase task importance and semantic consistency with teacher predictions.
    - It localizes task-critical semantic phrases in ground-truth answers and uses phrase-level consistency to balance JSD distillation with ground-truth supervision, emphasizing teacher information only where it is semantically consistent.
    - RSKD improves over compared student-based baselines on DrivingVQA and LingoQA and remains competitive on MapLMv2.

- [DriveMind: Mind-Evolving Belief Tracking for Closed-Loop Autonomous Driving](https://arxiv.org/abs/2610.32069)
  - Yan Shi, Kehua Chen, Jiarui Qi, Yihong Tang, Haicheng Liao, Yinhai Wang
  - Publish Date: 2026.10.23
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - DriveMind is an MLLM-based driving framework that maintains multiple hypotheses about a traffic scene simultaneously and updates their weights as new frames arrive, instead of reasoning from scratch and committing to a single explanation at each frame.
    - Inspired by particle filtering, the framework propagates each hypothesis through a VLM, scores it against the current observation, and resamples to preserve diversity, helping avoid locking onto wrong interpretations in ambiguous scenes.
    - On Bench2Drive, adding belief tracking to the same driving pipeline raises Driving Score from 68.50 to 81.37 and Success Rate from 41.36% to 54.09%, with the largest gains on ambiguous scenarios such as unsignalized intersections and oncoming-traffic interactions.

- [Measuring the Reasoning-Action Coupling in Driving Vision-Language-Action Models through Counterfactuals](https://arxiv.org/abs/2610.30953)
  - Gabriel Manalu, Saad Wazir, Thao Do, Seongah Kim, Hyeontaek Hwang, Tolcha Yalew Kidane, Daeyoung Kim
  - Publish Date: 2026.10.22
  - Task: Reasoning
  - Summary：
    - Applies causal counterfactual interventions to four driving vision-language-action models across different benchmarks to test whether generated reasoning tracks the causes of their trajectories.
    - Perturbs the models' own reasoning and constructs scene-level counterfactuals via photorealistic removal of key objects named in the reasoning.
    - Finds that the reasoning presented by these models is weakly coupled to their driving behavior, limiting the explainability these systems are intended to provide.

- [FaultGene: LLM-Assisted Fault-Augmented Test Generation for Hardware-in-the-Loop Validation of Autonomous Driving Systems](https://arxiv.org/abs/2610.29969)
  - Chaoran Yuan, Fadi Kurdahi
  - Publish Date: 2026.10.21
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - FaultGene is an LLM-assisted framework for automated generation of executable fault-augmented tests for Hardware-in-the-Loop (HIL) fault-resilience validation of autonomous driving systems.
    - Given a baseline Scenic/CARLA scenario and a structured fault specification, it generates fault-augmented test cases capturing HIL-level fault injection effects, using offline refinement with semantic-consistency checks and execution-level feedback.
    - The resulting generator produces fault-augmented tests directly at deployment time without manually engineered reference executions or repeated refinement loops.

- [Perceives but Doesn't Brake: A Perception-Action Binding Gap in Reasoning Driving VLAs](https://arxiv.org/abs/2610.28184)
  - Matteo Cercola, Katie Z Luo, Simone Formentin, Marco Pavone
  - Publish Date: 2026.10.20
  - Task: Planning
  - Summary：
    - Identifies a perception-action binding gap in reasoning-augmented VLA driving models: hazards are encoded in visual representations, but longitudinal plans are dominated by ego-speed history and respond only weakly to hazard proximity or the model's reasoning trace.
    - Shows the trajectory generator can brake but may fail due to this gap, and without retraining injects hazard-conditioned energy into the frozen flow-matching sampler of Alpamayo-1.5 to restore the missing coupling at generation time.
    - With exact obstacle geometry, guidance cuts footprint intrusion from 58.1% to 14.5%, recovers safe braking when sufficient stopping distance remains, eliminates collisions in the braking-relevant closed-loop battery, and reverses plan dependence from ego speed to obstacle range.

- [When Does Experience Memory Help Closed-Loop LLM Driving Agents? A Controlled Evaluation with Resampled Warmup Pools, Token-Matched Fillers, and Audited Baselines](https://arxiv.org/abs/2610.27714)
  - Yingxin Jia, Xuanyi Li
  - Publish Date: 2026.10.20
  - Task: Control
  - Summary：
    - The paper presents a controlled evaluation of when experience memory helps a closed-loop LLM driving agent on an audited HighwayEnv testbed.
    - It treats the warmup pool as a resampled random factor and adds token-matched irrelevant-filler controls, oracle-certified diagnostics, caution-pricing metrics, and quantified audits of baseline ports.
    - The evaluation finds that headline memory gains depend on the warmup draw, no tested retrieval design exceeds token-matched filler, representational sophistication is not robustly operative, and baseline port quality can silently invert conclusions.

- [Cartender: Verifiable Language-Conditioned Driving by Learning the Drives Not Taken](https://arxiv.org/abs/2610.26390)
  - Zhiwen Chen, Benjin Zhu, Yan Xie, Jun Ma
  - Publish Date: 2026.10.19
  - Task: Planning
  - Summary：
    - Cartender learns from counterfactual branches to construct matched and mismatched instruction-action pairs from real recordings without a simulator.
    - It uses a learned scene-language compatibility score to regulate language conditioning and a reward-trained language residual to re-rank generated trajectory candidates.
    - On WOD-E2E, Cartender improves same-scene paired instruction success and RFS while reducing infeasible-instruction execution compared with matched-only imitation.

- [Think Densely, Act Sparsely: Latent Expert Cognitive Chains for Vision-Language-Action Autonomous Driving](https://arxiv.org/abs/2610.25734)
  - Jie Wang, Guang Li, Zhijian Huang, Jinlong Li, Chenxu Dang, Hangjun Ye, Yahong Han, Long Chen
  - Publish Date: 2026.10.19
  - Task: End-to-End
  - Summary：
    - Proposes LECDrive, a Vision-Language-Action autonomous driving framework that implements the "Think Densely, Act Sparsely" paradigm by embedding a progressive chain of latent expert cognition within the VLA model.
    - Uses compact task-specific latent tokens to internalize dense visual, semantic, and geometric knowledge from foundational vision models including DINOv3, SAM3, and DepthAnything3, with curriculum-style supervision.
    - Demonstrates consistent improvements across autonomous driving benchmarks for object perception, state prediction, and trajectory planning.

- [Scene-Adaptive VLA: Efficient Autonomous Driving via Dynamic Layer Routing](https://arxiv.org/abs/2610.24590)
  - Yujia Yang, Quan Yuan, Jiawei Fan, Yang Li, Tiange Fu, Xiaoyuan Fu, Guiyang Luo, Jinglin Li
  - Publish Date: 2026.10.17
  - Code: [Scene-Adaptive VLA](https://github.com/yang-luvu/Scene-Adaptive-VLA)
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Proposes Scene-Adaptive VLA, an efficient framework that uses dynamic layer routing to adjust active parameters based on real-time driving scenes.
    - Characterizes model-perceived scene complexity through frame-level temporal scene variations and decision deviations, encoding this into scene-aware tokens alongside two specialized queries.
    - A budget-conditioned layer routing mechanism allocates the active parameter ratio and selects layer combinations, reducing inference-time computational overhead by 53.5% on Bench2Drive with negligible degradation in driving and language capabilities.

- [STRIDE: Evaluating Spatiotemporal Reasoning in Driving Edge Cases](https://arxiv.org/abs/2610.22795)
  - Lieqi Liu, Rui gao, Jia-Chen Gu, Wenbo Hu, Zhaobin Mo, Ahmadreza Moradipari, Nejib Ammar, Wei Wang, Nanyun Peng
  - Publish Date: 2026.10.16
  - Project Page: [STRIDE](https://pluslabnlp.github.io/STRIDE/)
  - Task: Reasoning
  - Summary：
    - Introduces STRIDE, an object-centric benchmark for long-tail, safety-critical driving scenarios covering six task families: spatial perception, spatial understanding, temporal memory, temporal extrapolation, trajectory prediction, and scene-context awareness.
    - Pairs multiple-choice questions probing individual spatiotemporal judgments with free-form visual question answering requiring detailed scene explanations and justifications of driving decisions.
    - Evaluates 12 proprietary, open-weight, and driving-specialized models, with the best performer reaching only 43.4% average multiple-choice accuracy versus an approximately 20% random-choice baseline, exposing safety-critical spatiotemporal reasoning limitations.

- [SafeDriveVLA: Navigation-Conditioned World Model Dreaming for Conflict-Aware End-to-End Autonomous Driving](https://arxiv.org/abs/2610.20609)
  - Shaoyuan Xie, Zihan Zhang, Jingxuan Wang, Jiashu Qu, Xiaoqing Liang, Lingdong Kong, Junchi Lu, Henrik I. Christensen, Qi Alfred Chen
  - Publish Date: 2026.10.14
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Proposes SafeDriveVLA, the first driving VLA that predicts a three-level navigation-compliance mode to decouple conflict reasoning from action generation.
    - Uses navigation-conditioned world model dreaming, imagining strict navigation following to inform safety prediction, and presents a benchmark suite for navigation following, conflict awareness, and adversarial robustness.
    - Achieves 88.16 Driving Score and 68.64% Success Rate on Bench2Drive, lifts closed-loop language following by 49.3%, and reduces collisions under unsafe instructions from 60 to 38 compared to the best SimLingo variant.

- [DriveWLA: Unifying Future Dynamics and Scene Semantics through World-Language-Action Modeling for Autonomous Driving](https://arxiv.org/abs/2610.17903)
  - Shuzheng Wang, Haoxuan Li, Shengzhen Li, Chenxi Wu, Yajing Sun, Lu Hou, Wenyu Liu, Xinggang Wang
  - Publish Date: 2026.10.13
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [HUGSIM](https://github.com/hugsim/hugsim), [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - DriveWLA is a unified World-Language-Action model based on Mixture-of-Transformers (MoT) that jointly models semantic understanding, future scene dynamics, and trajectory generation, with three experts: a World Expert, a Language Expert, and an Action Expert.
    - It introduces Cross-Expert Attention to enable controlled information flow across experts and align semantic and dynamic representations, and applies Flow-GRPO reinforcement learning post-training to refine the Action Expert.
    - DriveWLA achieves 92.3 PDMS on NAVSIM v1 and 90.1 EPDMS on NAVSIM v2, and demonstrates strong zero-shot generalization to HUGSIM, nuScenes, and Bench2Drive.

- [OccWAM: Occupancy World-Action Models with Joint Scene-to-Ego Flow Matching](https://arxiv.org/abs/2610.17688)
  - Qihang Huang, Wenhui Huang, Collister Chua, Shiyu Fang, Zhan Chen, Songyan Zhang, Zhidong Wang, Daiying Tian, Chen Lv
  - Publish Date: 2026.10.13
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - OccWAM is an occupancy-native world-action model that jointly generates dense future occupancy and continuous ego trajectories via flow matching conditioned on scene representations.
    - It introduces scene-to-ego world-action flow matching, a two-stage formulation that first predicts scene-centric occupancy and an absolute ego trajectory, then re-indexes the predicted world into future ego frames for action-aligned planning.
    - It preserves explicit semantic geometry without pixel synthesis and achieves state-of-the-art performance on Bench2Drive and nuScenes for closed-loop driving, open-loop planning, and future occupancy prediction.

- [TacitVLA: Reasoning Vision-Language-Action Models Without Reasoning Latency](https://arxiv.org/abs/2610.17540)
  - Jack Lu, Yurong You, Boyi Li, Yulong Cao, Thomas Tian, Chaowei Xiao, Xiangyu Chen, Wenjie Luo, Boris Ivanovic, Marco Pavone, Yan Wang
  - Publish Date: 2026.10.13
  - Project Page: [TacitVLA](https://tacitvla.github.io)
  - Task: Reasoning
  - Summary：
    - TacitVLA is a reasoning Vision-Language-Action model whose action expert never attends to the reasoning it generates for the current call, showing that actions need not wait for or condition on decoding the reasoning text to benefit from reasoning supervision, since the supervision already improves the backbone representation.
    - On long-horizon tasks where the reasoning text also serves as episodic memory, TacitVLA can generate each memory entry during action execution rather than before acting.
    - Evaluated on four benchmarks spanning manipulation and autonomous driving (RoboMME, RMBench, LIBERO, PhysicalAI-AV), it matches its explicit-reasoning counterpart at up to 3.4x lower latency and matches the latency of the same architecture trained without reasoning at up to +17.1% success, surpassing prior best results on RoboMME Counting (82.7% vs. 66.8%) and RMBench (77.5% vs. 56.5%).

- [AUGUstus: Autonomous Driving VLA Model with Unified Generation and Understanding](https://arxiv.org/abs/2610.16985)
  - Yuqi Ye, Caigao Jiang, Zhuonan Wang, Congyuan Pei, Chao Qu, Changhao Peng, Junhong Lin, Qize Yu, Zetian Song, Guangzhao Fu, Chongruo Wu, Shiyu Huang, Shuchang Zhou, Honggou Yang, Wei Gao
  - Publish Date: 2026.10.12
  - Project Page: [AUGUstus](https://augustus-ad.github.io)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - AUGUstus is an autonomous-driving VLA model that unifies diffusion-based action generation and autoregressive chain-of-thought understanding in one model, with AUGUstus-mode ordering action generation before CoT for low-latency inference.
    - It introduces AUGUstus-GRPO, a unified GRPO algorithm that jointly optimizes action and CoT, while joint CoT supervision preserves VLM spatial understanding for safer and more accurate trajectories.
    - Experiments show state-of-the-art planning with 94.6 PDMS on NAVSIMv1 and 90.7 EPDMS on NAVSIMv2, and on nuScenes 0.27 m average L2 error and 0.05% average collision rate, achieving 12 Hz real-vehicle operation.

- [Language2Drive: Do Vision-Language-Action Models Really Follow the Instructions in Autonomous Driving?](https://arxiv.org/abs/2610.16634)
  - Zihan You, Zehua Fan, Wenqi Lyu, Aoqi Wang, Ni Wang, Yifei Yang, Linge Zhao, Huan Li, Sining Ang, Yuguang Yang, Jueyu Chen, Xiangyu Li, Qianshan Wei, Jieyuan Pei, Yuxin Wang, Zhiwen Chen, Jiaqi Li, Wenxuan Song, Yanyuan Qiao, Benjin Zhu, Haoang Li, Yan Wang
  - Publish Date: 2026.10.12
  - Task: End-to-End
  - Summary：
    - Language2Drive is a benchmark for testing whether Vision-Language-Action models actually follow natural-language instructions in autonomous driving, using paired counterfactual units that hold the scene fixed and change only the instruction.
    - It evaluates instruction-following across closed-loop CARLA simulation, reconstructed real-world scenes, and open-loop driving benchmarks, including the released CARLA-Language2Drive simulator with purpose-built maps.
    - Results reveal a mismatch between strong driving competence and weak language control: 93.2% of successful rollouts lack a successful counterpart under the alternative feasible instruction, exposing limitations of isolated success and conventional driving scores.

- [Directional Pullback Regularization for Long-Horizon Rollout of Latent World Models in Autonomous Driving](https://arxiv.org/abs/2610.16139)
  - Shatadal Mishra, Ahmadreza Moradipari, Nejib Ammar
  - Publish Date: 2026.10.12
  - Task: Prediction
  - Summary：
    - Introduces Directional Pullback Regularization (DPR), a training-time method that defines a kinematics-aware anisotropic Riemannian metric in decoded state space and pulls it back through the decoder Jacobian to the latent manifold, preserving the original encoder-dynamics-decoder backbone.
    - DPR assigns higher cost to latent directions that decode to lateral vehicle motion, improving long-horizon latent rollout for autonomous driving.
    - Evaluated on open-loop ego-motion rollout over a common 10-second horizon with 1-, 3-, 5-, and 10-step training rollout lengths, DPR achieves lower 10-second final displacement error than both ULR and EPR, reducing error by approximately 44% for 3-step models and yielding the strongest control-relevant tradeoff at 10 steps.

- [YOUDrive: Driving Style as a Composable Direction for End-to-End Autonomous Driving](https://arxiv.org/abs/2610.14802)
  - Guantian Zheng, Lidong Yu, Tianyu Gao, Jiaxing Chen, Jiashu Li, Chen Lv
  - Publish Date: 2026.10.10
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - YOUDrive is a vision-language-action planner for continuous and composable driving-style control, distilling each teacher's behavior into a task vector that induces a style direction in the planner's representation.
    - These style directions can be scaled and combined at inference without retraining the backbone, while a flow-matching decoder models a multimodal trajectory distribution and generates kinematically feasible motion alternatives.
    - It introduces the Style Alignment Score (SAS) and, on NAVSIM navtest, demonstrates monotonic assertiveness control across six teacher-derived personas with PDMS above 0.90 and up to 0.954.

- [Reflect-VLA: Internalizing Reflective Guidance via Dual-Path On-Policy Self-Distillation for Autonomous Driving](https://arxiv.org/abs/2610.13453)
  - Yuechen Luo, He Chong, Fang Li, Shaoqing Xu, Hexin Zhang, Ruiqi Zhang, Ziying Song, Lei Yang, Zhi-Xin Yang, Fuxi Wen
  - Publish Date: 2026.10.09
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Reflect-VLA internalizes Reflective Guidance as training-time privileged information via Dual-Path On-Policy Self-Distillation (Dual-OPSD), turning trajectory evaluation into explicit diagnoses and corrective instructions.
    - Dual-OPSD uses the driving score only to route student-generated trajectories, distilling dense token-level corrective distributions from the teacher for risky trajectories while applying self-imitation to preserve reliable ones.
    - The teacher is progressively constructed through Driving-Knowledge Pretraining, Planning-and-Refinement SFT, and Self-Refinement Rejection Sampling; at inference, Reflect-VLA generates trajectories in a single pass without explicit guidance or iterative refinement, reducing training time by over 90% compared with RL.

- [ManeuverFlow: Maneuver Hypothesis Generation with Future Evidence for Trajectory Evaluation and Refinement in End-to-End Autonomous Driving](https://arxiv.org/abs/2610.13409)
  - Yuhao Wei, Yong Chen, Chen Yang, Yingchen Wang, Delin Ouyang, Lingfeng Qi, Qi Lan, Zhanhua Zhang, Jie Li, Guofa Li
  - Publish Date: 2026.10.09
  - Code: [ManeuverFlow](https://github.com/wyh-autonomy/maneuverflow)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ManeuverFlow generates trajectories for distinct driving intentions in one step using a maneuver-routed mixture-of-experts MeanFlow field and Gaussian mixture prior.
    - It evaluates and refines candidates with current and future evidence from a world model, predicting PDM factors and local Frenet residuals for joint re-scoring.
    - With a lightweight TransFuser-style ResNet-34 backbone, it achieves 90.6 PDMS and 90.1 EPDMS on NAVSIM v1/v2 navtest, and top PDMS* scores on WorldEngine's 3DGS closed-loop benchmark.

- [PlanWAM: Planning-Shaped Future Representations for End-to-End Autonomous Driving](https://arxiv.org/abs/2610.11382)
  - Jinchang Xu, Hongda Yu, Fengwei Dong, Wenhui Huang, Xi Wei, Yongzhi Liu, Sunan Zhang, Jirao Wang, Chen Lv, Bingbing Li, Guodong Yin, Weichao Zhuang
  - Publish Date: 2026.10.08
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [HUGSIM](https://github.com/HUGSIM/HUGSIM)
  - Summary：
    - PlanWAM is a Planning-Shaped World Action Model that lets the planning task shape future-state representations so they retain the information most useful for planning.
    - It combines a Temporal Register Pyramid for recency-aware history compression, a privileged future posterior branch shaped by trajectory-planning objectives, and Hindsight-to-Foresight Distillation to train a history-only prior.
    - The predicted planning-shaped future latent serves as planning context to guide trajectory generation and selection, achieving 93.8 PDMS / 90.9 EPDMS on NAVSIM-v1/v2 navtest and 38.7 HD-Score on HUGSIM in zero-shot closed-loop evaluation.

- [VGGTWorld-VLA: Intent-Conditioned 3D World Evolution for Autonomous Driving](https://arxiv.org/abs/2610.11161)
  - Zhaoyang Liu, Kun Jiang, Ziying Song, Diange Yang
  - Publish Date: 2026.10.08
  - Task: Prediction
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - VGGTWorld-VLA extends VGGT-World with intention-conditioned 3D world evolution for autonomous driving, enabling controllable future geometry prediction under alternative ego actions.
    - It introduces an action-semantic conditioning mechanism that injects driving semantics and ego-motion representations into the future-token stream, along with a geometry-language-action bridge for joint conditioning on historical geometry, VLA semantic features, and maneuver/trajectory representations.
    - Evaluated on NAVSIM, the method achieves competitive geometry prediction performance, and ablation studies validate the effectiveness of semantic and action conditioning.

- [AffordDrive3D: Affordance-Aware World-Action Modeling with Spatial Understanding](https://arxiv.org/abs/2610.11060)
  - Tianhui Cai, Xinglong Sun, Chao Fang, Zhenxin Li, Rui Song, Jose M. Alvarez, Yunxiang Mao, Jiaqi Ma, Langechuan Liu
  - Publish Date: 2026.10.08
  - Project Page: [AffordDrive3D](https://afforddrive3d.github.io/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - AffordDrive3D is an affordance- and geometry-aware world-action model that jointly learns future action-relevant regions and spatial structure for autonomous driving.
    - It forecasts drivable areas and collision-critical regions using a VLM backbone, while predicting future geometry from RGB world-model latents.
    - On NAVSIM, it achieves state-of-the-art performance with 91.3 PDMS and 89.9 EPDMS, demonstrating the effectiveness of jointly modeling future affordances and geometry for trajectory planning.

- [Explicit Geometric Chain-of-Thought for Vision-Language-Action in Autonomous Driving](https://arxiv.org/abs/2610.10390)
  - Xingtai Gui, Yucheng Zhou, Dongqian Guo, Jiahao Gong, Feiyang Tan, Jianbing Shen
  - Publish Date: 2026.10.07
  - Task: Planning
  - Summary：
    - GeoCoTDrive is an explicit geometric chain-of-thought framework that grounds geometry in a planning-oriented manner for VLA-based autonomous driving.
    - It follows a "think with 2D first, drive with dedicated 3D priors" paradigm, grounding decision-critical 2D regions and retrieving localized 3D priors from a geometric foundation model for trajectory generation.
    - It introduces planning-relevant grounding and the PlanningGrounding dataset, improving safety-critical planning performance on end-to-end autonomous driving benchmarks.

- [Beyond Policy Support: Interaction Constrained Offline Reinforcement Learning for Autonomous Driving](https://arxiv.org/abs/2610.09763)
  - Mahmoud Selim, Cristina Cipriani, Karl Henrik Johansson
  - Publish Date: 2026.10.07
  - Project Page: [ICDP](https://mahmoud-selim.github.io/ICDP/)
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuplan.org/)
  - Summary：
    - Introduces interaction distribution shift (IDS) as a failure mode in offline reinforcement learning for interactive autonomous driving, where an ego trajectory may be marginally well supported but poorly supported jointly with surrounding-agent behavior.
    - Proposes Interaction-Constrained Drive Policy (ICDP), an offline RL framework that decomposes joint-support degradation into ego-support and residual interaction-support components, recovered via contrastive density-ratio estimation without explicit joint-density modeling, surrounding-agent prediction, or reactive rollouts.
    - Closed-loop evaluations on nuPlan, InterPlan, and real-world truck experiments show ICDP suppresses high-value yet interaction-unsupported trajectory selections and improves performance in interaction-critical driving scenarios.

- [Not All Uncertainty Matters: Simulation-in-the-Loop Fast-Slow Reasoning for Decision-Critical Autonomous Driving System](https://arxiv.org/abs/2610.09520)
  - Jiayi Chen, Shuai Wang, Guangxu Zhu, Derrick Wing Kwan Ng, Chengzhong Xu, Kaibin Huang
  - Publish Date: 2026.10.07
  - Task: Planning
  - Summary：
    - Proposes SIGMA, a simulation-in-the-loop framework for task-oriented fast-slow collaboration that decides when cloud reasoning should influence time-critical autonomous driving decisions.
    - Embeds the planner into uncertainty assessment and evaluates plausible scene realizations under semantic and geometric uncertainty to estimate the expected reduction in planning cost.
    - Introduces expected planning gain (EPG) for cloud invocation, cloud-guidance integration, and request prioritization under deadline and resource constraints; CARLA experiments reduce unnecessary cloud interactions by 50%, improve navigation success by more than 6%, and cut finish time by up to 26.2% in dynamic scenarios.

- [Controllable Crowd Generation through World-Model Planning](https://arxiv.org/abs/2610.09438)
  - JunGyu Lee, Jisu Shin, Seunghyun Shin, Hae-Gon Jeon
  - Publish Date: 2026.10.07
  - Project Page: [Ctrl-CWM](https://jungyu0413.github.io/Ctrl-CWM)
  - Task: Planning
  - Summary：
    - Ctrl-CWM is a multi-agent Controllable Crowd World Model that integrates crowd generation and run-time control by adapting world-model planning with imagined futures to crowd simulation.
    - It consists of an encoder for human motion dynamics, an actor proposing pedestrian displacements, a critic evaluating imagined crowd trajectories, and a planner selecting actions using critic scores and user costs.
    - Experiments show Ctrl-CWM outperforms the state-of-the-art on most crowd realism and collision metrics and adapts crowd behaviors to user-specified objectives introduced during simulation without retraining.

- [Transferable Spatial Temporal Coherence Adversarial Attack on Black-Box Vision Language Models for Autonomous Driving](https://arxiv.org/abs/2610.08331)
  - Heyam Bin Jahlan, Areej Alhothali, Abeer Alhothali
  - Publish Date: 2026.10.06
  - Task: Perception
  - Datasets: [BDD100K](https://bdd-data.berkeley.edu/), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces Spatial Temporal Coherence Adversarial Attack (STCA), a novel black-box adversarial attack targeting VLM models used for autonomous driving scenes.
    - STCA consists of three stages: modality expansion with caption-guided frame selection, spatial attack for effective perturbation, and STCA attack disrupting cross-frame temporal coherence via motion-guided masks.
    - Experiments on BDD100K and nuScenes against Video LLaVA-7B, Qwen2.5-VL-7B, and Dolphin show high attack success rates with high SSIM, revealing VLM vulnerability and the need for robust defenses.

- [Retrieval-Augmented Large Language Model Decision-Making for Autonomous Driving Guided by Chinese Philosophical Wisdom](https://arxiv.org/abs/2610.03948)
  - Xiaojun Bi, Xiaoyuan Ma, Yiwen Sun, Tianren Huang, Chaoran Liu, Bokai Huang, Hao Yang, Baichuan Mo
  - Publish Date: 2026.10.02
  - Task: Planning
  - Datasets: [Highway-env](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary：
    - CPW-Drive, a closed-loop retrieval-augmented generation (RAG) framework that incorporates value guidance derived from Chinese philosophy into autonomous driving decision-making.
    - Introduces Physics-aware Spatial Similarity Retrieval (PSSR) to retrieve physically relevant historical cases by comparing vehicle layouts and velocity-extrapolated states.
    - Achieves success rates of 93.0%, 86.0%, and 72.0% on Highway-env's multilane highway-driving task, outperforming the strongest baseline by 8.0, 22.5, and 25.0 percentage points, while maintaining the highest collision-free step count and low lane-change frequency.

- [Localized Conformal Safety Monitoring with Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2610.02765)
  - Luís Marques, Rong Fang, Disha Kamale, Dmitry Berenson
  - Publish Date: 2026.10.02
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - SLLCP is a post-hoc calibration layer over frozen VLMs that transforms unreliable predictions into probabilistically calibrated safety prediction sets.
    - SLLCP introduces a localized procedure that upweights relevant past experience when calculating uncertainty thresholds, providing label-conditional finite-sample distribution-free coverage under exchangeability.
    - Evaluated over 15k CARLA trajectories, SLLCP correctly flags 89.6% of collision-causing trajectories with a Qwen backbone and 88.4% with a Cosmos backbone, versus 4.6% and 39.1% for the base VLMs.

- [Towards Reliable Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2610.01531)
  - Manasa Mariam Mammen, Priyanka Mary Mammen, Zafer Kayatas, Stefan Wagner
  - Publish Date: 2026.10.01
  - Task: VQA
  - Summary：
    - Evaluates five VLMs (Qwen3.5-9B, Gemma4-E4B, LLaVA-OneVision-7B, DriveFusion/DriveFusionQA-4B, and NVIDIA Alpamayo-1.5-10B) across four driving-related QA datasets with single-frame, multi-view, multi-frame, and monocular visual input settings.
    - Shows that visual corruption effects on accuracy and confidence reliability vary across models, datasets, and input settings, with differing impacts under degraded visual conditions.
    - Applies Visual Evidence Augmentation (VEA), a recent inference-time method, finding inconsistent improvements in model reliability under degraded visual conditions.

- [ReWAM: Reciprocal World Action Models for Interactive Autonomous Driving](https://arxiv.org/abs/2609.39245)
  - Benshan Ma, Pei Liu, Ruiguo Zhong, Lang Zhang, Mingyue Feng, Yaonong Wang, Jun Ma
  - Publish Date: 2026.09.30
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ReWAM is a game-theoretic world action modeling framework that captures the reciprocal influence between the ego agent and other agents by representing them as conditional responders whose actions are mutually influenced.
    - It instantiates a Level-k response hierarchy where role-specific ego and other action DiTs exchange compact strategy tokens through cross-agent attention while remaining grounded in a shared representation of the future driving world.
    - Evaluated on the NAVSIM dataset, ReWAM achieves state-of-the-art performance, with particularly significant improvements in interactive scenarios, validating that modeling reciprocal responses provides a more effective foundation for interaction-aware world action generation.

- [Vision-Language-Action Autonomous Driving Agent with Language-based Memory](https://arxiv.org/abs/2609.38641)
  - Kai Yan, Xiangyu Chen, Yulong Cao, Alex Naumann, Peter Karkus, Yan Wang, Jef Packer, Alex Schwing, Yuxiong Wang, Boris Ivanovic, Wenjie Luo, Marco Pavone
  - Publish Date: 2026.09.29
  - Task: End-to-End
  - Summary：
    - AD-Memo, a general-purpose VLA driving agent with language-based memory, outputs memory as an extension of its Chain-of-Thought (CoT) to record surrounding objects critical to driving; this memory becomes part of the agent's future input.
    - It curates memory-based datasets and trains VLAs with a two-stage recipe: Supervised Fine-Tuning (SFT) and Da Capo, a novel semi-closed-loop Reinforcement Learning (RL) algorithm that uses trajectory-level advantage for memory and step-level advantage for driving.
    - Across scenarios such as all-way stops and general driving, AD-Memo improves driving quality, enables better question answering on driving scenes, and produces plug-and-play memory for other models.

- [PhysWAM: Physically Consistent World Action Model for Autonomous Driving](https://arxiv.org/abs/2609.37970)
  - Dhruv Parikh, Fengcheng Yu, Quankai Gao, Jiawei Yang, Junjie Ye, Maulik Bhatt, Thang Vu, Charles Ochoa, Rowan McAllister, Igor Vasiljevic, Rajgopal Kannan, Viktor Prasanna, Vitor Guizilini, Yue Wang
  - Publish Date: 2026.09.29
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - PhysWAM is a unified world-action model for autonomous driving that co-denoises multiview video, metric depth, and ego motion within a single flow-matching transformer.
    - It introduces Coupled Point Projection (CPP), a geometric constraint that unprojects generated depth into 3D points, transforms them using generated SE(3) ego motion, and minimizes their distance to LiDAR points transformed using recorded ego motion.
    - PhysWAM achieves strong planning performance on NAVSIM v1 and v2, transfers zero-shot to unseen driving environments, and generates accurate metric depth and temporally coherent video, with CPP improving both planning and depth prediction.

- [ExceptionDrive: A Planning-Oriented Counterfactual Corner-Case Benchmark for Autonomous Driving](https://arxiv.org/abs/2609.37871)
  - Ziyi Luo, Zhe Sun, Yehao Lu, Lei Zhou, Lisheng Wu, Xuewei Li, Zequn Qin, Xi Li
  - Publish Date: 2026.09.29
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - ExceptionDrive is a planning-oriented counterfactual corner-case benchmark that inserts safety-critical hazards into real nuScenes scenes via VLM-assisted screening, localized multi-view editing, and quality auditing.
    - It defines 21 tasks across six safety families, with hazard/conflict regions, local safety constraints, acceptable responses, and reference-free metrics UR, HCC, HPR, and CTS to evaluate edited predictions.
    - It reveals frequent hazard-region intrusions and insufficient clearance among seven representative planners, and introduces a Reminder Agent that converts visual evidence and a shared taxonomy into structured hazard records to guide a VLM-based decision agent, improving zero-shot strategy accuracy and reducing under-warning.

- [Speed in the Blind Spot: An Interpretability Analysis of Dynamic Perception in VLMs for Autonomous Driving](https://arxiv.org/abs/2609.37046)
  - Katharina Winter, Stefan Englmeier, Fabian B. Flohr
  - Publish Date: 2026.09.29
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - This paper studies velocity understanding in VLMs for autonomous driving as a controlled diagnostic across surrounding-agent speed, current ego speed, and short-horizon future ego-speed proposal on nuScenes.
    - It evaluates open-weight general-purpose and PhysicalAI VLMs, together with the driving-oriented Alpamayo-1.5 Vision-Language-Action model, using verbal evaluation, temporal perturbations, counterfactual ego-speed hints, and linear probes of hidden representations.
    - The results reveal distinct failure modes: current ego speed is often internally accessible but poorly verbalized, multiple frames and frame order are rarely exploited, and driving specialization strengthens some motion representations without guaranteeing reliable readout or temporal grounding.

- [RoXDrive: Closed-Loop Reinforcement Learning for End-to-End Autonomous Driving via Action-Faithful Rollouts](https://arxiv.org/abs/2609.36851)
  - Hongbin Lin, Chaoda Zheng, Yiming Yang, Xiangyu Li, Shijia Chen, Jinhao Deng, Kangjie Chen, Dongbin Zhang, Jie Feng, Yu Zhang, Xianming Liu, Shuguang Cui, Boyang Wang, Zhen Li
  - Publish Date: 2026.09.29
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - RoXDrive is a plug-and-play closed-loop reinforcement learning framework for end-to-end autonomous driving that identifies action-faithful world-model rollouts to avoid action-vision mismatch.
    - It uses model pre-training with an Action-Vision Faithfulness Evaluator for inverse dynamics estimation and geometry-aware auxiliary trajectory supervision, followed by action-faithful RL post-training with dense safety-aware scoring and scene-level closed-loop optimization.
    - Experiments on nuScenes and an in-house dataset with over 130K training scenarios show consistent gains across planners, reducing safety violations by 27.6% with DiffusionDrive on nuScenes and 33.7% with Qwen3-VL on internal data.

- [World4Scorer: Outcome-Grounded World Modeling for Autonomous Driving](https://arxiv.org/abs/2609.36438)
  - Jieyuan Pei, Meiyi Lu, Sining Ang, Yubo Zhao, Zhangyi Hu, Mingwei Xu, Haokai Ding, Wei Li, Zihan You, Jianwei Zheng, Li Yu, Yifeng Pan, Ji Tao, Rongjunchen Zhang, Yan Wang
  - Publish Date: 2026.09.29
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [OGBench-Cube](https://github.com/seohongpark/ogbench)
  - Summary：
    - World4Scorer builds a trajectory-conditioned JEPA-style scorer for generate-and-select planners, predicting a state for each candidate and reading candidate scores from that state.
    - It supervises all candidate states with simulator outcome labels, anchors the predictor to the executed trajectory's observed future, and uses a scene-matched low-score bank plus inertial re-ranking.
    - It achieves state-of-the-art NAVSIM-v2 performance, strong adapted closed-loop Bench2Drive results, and improves manipulation planning on OGBench-Cube with LeWM.

- [RefineDrive: Reliable Failure-Guided Learning for Vision-Language-Action Driving](https://arxiv.org/abs/2609.35078)
  - Zhe Sun, Ziyi Luo, Yehao Lu, Lei Zhou, Xi Li
  - Publish Date: 2026.09.28
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - RefineDrive is a failure-guided post-training framework for Vision-Language-Action autonomous driving that learns from self-generated failures through reliable diagnosis, minimum-correction target retrieval, and safety-aware reinforcement learning.
    - It derives structured, verifiable feedback on collisions and drivable-area violations from simulator states, retrieves hard-safety-constrained corrections from a clustered human trajectory bank, and uses correction SFT followed by GRPO with a Safety-Layered Reward.
    - On NAVSIM v1, RefineDrive improves a 4B base SFT policy from 87.7 to 91.7 PDMS and achieves 89.4 EPDMS on original NAVTEST scenes under NAVSIM v2 extended metrics without additional training.

- [CAR-VLA: Complexity-Aware and Risk-Adaptive Reasoning for Autonomous Driving](https://arxiv.org/abs/2609.34387)
  - Xiaolei Chen, Zhuolin He, Yuxuan Liang, Xu Li, Haotian Chen, Shi Fan, Mengyang Zhao, Wenjuan Meng, Zisheng Chen, Zhihao Zhu, Zhounan Jin, Hengli Wang, Qingfan Wang, Jiamei Liang, Bin Li, Xiangyang Xue
  - Publish Date: 2026.09.28
  - Code: [CAR-VLA](https://github.com/chenxl124578/CAR-VLA.git)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CAR-VLA is a unified driving VLA model that jointly considers scene complexity and dynamic risk to guide reasoning depth, urgency, and focus.
    - It maps four complexity-risk categories to three reasoning modes: Fast Intuition, Slow Thinking, and Reflex Response, with high-risk scenarios centered on the most critical hazard and immediate safe response.
    - Trained via progressive supervised learning linking scene assessment, reasoning-mode selection, and trajectory generation, followed by reasoning-augmented reinforcement learning, achieving competitive results on NAVSIM v1, NAVSIM v2, and Navhard.

- [AD-E2E-JEPA: A Joint-Embedding Predictive Architecture For End-to-End Autonomous Driving](https://arxiv.org/abs/2609.34085)
  - Haoran Zhu, Wancong Zhang, Yann LeCun, Anna Choromanska
  - Publish Date: 2026.09.28
  - Code: [AD-E2E-JEPA](https://github.com/HaoranZhuExplorer/AD-E2E-JEPA)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Systematically evaluates existing action-conditioned JEPA world models (LeWM, DINO-WM, JEPA-WM) for end-to-end autonomous driving using a goal-conditioned zero-shot planning setting.
    - Proposes AD-E2E-JEPA with a SIGReg-regularized learnable projector that reduces planning patches by 16× and embedding dimension by 4×, achieving a 100× inference speedup while retaining planning performance.
    - Achieves 67.3/72.9 EPDMS on NAVSIMv2 in goal-conditioned zero-shot planning, and the self-supervised pretrained projector improves downstream imitation learning from 80.2 to 85.4 EPDMS.

- [MomWorld: Momentum-Aware Latent World Model for Long-Horizon Autonomous Driving](https://arxiv.org/abs/2609.33737)
  - Ziying Song, Shengkai Zhang, Lei Yang, Haozhuang Chi, Yuchen Liu, Jiangtao Su, Lin Liu, Ziyang Liu, Chen Lv
  - Publish Date: 2026.09.27
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - MomWorld is a momentum-aware latent world model for long-horizon planning that extracts scene motion trends from historical-to-current observations and propagates latent momentum into future horizons.
    - It jointly predicts future configuration and momentum states with a learnable momentum persistence mechanism, scene-conditioned momentum updates, and a scene-adaptive reset gate to suppress stale momentum under abrupt changes.
    - It introduces MoFlow, a momentum-conditioned flow-matching module with horizon-aware residual fusion, improving long-horizon planning consistency and reducing the average collision rate by 12.2% relative to MomAD over a 6-second planning horizon on NAVSIM, nuScenes, and Bench2Drive.

- [VehDyn: A Driving World Model Benchmark for Vehicle Dynamics](https://arxiv.org/abs/2609.33264)
  - Tianyi Wang, Wangsheng Du, Jiazhou Chen, Tianyi Zeng, Xiangyu Li, Jiseop Byeon, Yujin Wang, Yiming Xu, Yangyang Wang, Bingzhao Gao, Sikai Chen, Zhaomiao Guo, Junfeng Jiao, Christian Claudel, Alexandre Bayen
  - Publish Date: 2026.09.27
  - Task: Evaluation
  - Summary：
    - VehDyn is a driving world model benchmark for vehicle dynamics, built on a CARLA-CarSim co-simulation platform that couples photorealistic rendering with a validated multi-body dynamics model.
    - It contains 10,080 configurations from a full factorial design over vehicle types, tire-road friction coefficients, maneuvers, target speeds, scenes, and illuminations, each paired with synchronized position, velocity, and attitude sequences.
    - It introduces a hierarchical evaluation framework for trajectory alignment, kinematic consistency, and dynamic consistency, benchmarks 12 state-of-the-art video world models, and shows that trajectory metrics are nearly saturated while dynamic consistency remains challenging and visual quality weakly correlates with vehicle-dynamics fidelity.

- [RCVLA: 4D Radar-Grounded Semantic Reasoning and Trajectory Arbitration for Autonomous Driving](https://arxiv.org/abs/2609.32681)
  - Lianqing Zheng, Xiaokai Bai, Yixuan Luo, Runwei Guan, Minghao Liu, Zhiqiang Wei, Hui-liang Shen, Xichan Zhu, Zhixiong Ma
  - Publish Date: 2026.09.26
  - Task: Planning
  - Summary：
    - RCVLA is a radar-camera vision-language-action framework with a radar-grounded semantic reasoning stage (RCVLA-Sem) and a trajectory arbitration stage (RCVLA-Phys).
    - It constructs Cap4DR with 86,016 radar-image-text samples for alignment pretraining and OmniHD-QA with 520,161 question-answer pairs for instruction tuning across scene description, key-object reasoning, occupancy understanding, and trajectory planning.
    - RCVLA-Sem improves CIDEr by 9.92 points and reduces key-object velocity error by 21.9% over OmniDrive; RCVLA-Phys reduces average L2 error from 0.348 to 0.259 m and average open-loop collision rate from 0.576% to 0.175%.

- [From Scene Graphs to Answers: Selective Neuro-Symbolic Reasoning for Autonomous Driving](https://arxiv.org/abs/2609.32645)
  - Yiyao Wang, Pei Liu, Fangzhou Liu, Jun Ma
  - Publish Date: 2026.09.26
  - Task: VQA
  - Datasets: [NuScenes-QA](https://github.com/qiantianwen/NuScenes-QA), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces a query-adaptive neuro-symbolic reasoning framework for autonomous-driving question answering, with a hierarchical Spatiotemporal Scene Graph (STSG) that separates persistent object identities from frame-specific states and represents spatial relations and temporal transitions as explicit directed structures.
    - Uses a symbolic executor to resolve queries through exact graph operations and invokes an LLM only when symbolic execution abstains, with query-conditioned graph retrieval and evidence filtering preserving relation direction, temporal locality, and object semantics.
    - Achieves 80.63% overall accuracy on 5,916 NuScenes-QA questions under oracle perception, improving over the LLM-only configuration by 5.48 points with GPT-5.4-mini and 6.64 points with DeepSeek-V4-Flash, with largest gains on counting questions.

- [OneFixer: High-Quality and Consistent One-Step Autoregressive 3DGS Refinement for Driving Scenes](https://arxiv.org/abs/2609.32175)
  - Boseong Jeon, Junhyeop Lee, Juhan Cha, Hayoung Kim
  - Publish Date: 2026.09.26
  - Project Page: [OneFixer](https://onefixer-web.vercel.app/)
  - Task: Perception
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary：
    - OneFixer is a one-step autoregressive video-diffusion fixer for 3D Gaussian Splatting in driving scenes, trained in a single task-specific adaptation stage.
    - It uses a deployment-matched shared rollout where one-step predictions serve as causal context for flow matching while receiving direct pixel-space perceptual supervision, jointly learning fidelity and autoregressive robustness.
    - It exploits lane geometry and dynamic-agent states to improve geometric fidelity, achieving the lowest FVD, LPIPS, and DISTS at one step on Waymo and proprietary driving scenes, and reducing collision rate by one third in closed-loop simulation.

- [CausalDriveBench: Evaluating Causal Reasoning in Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2609.32157)
  - Narendiran Chembu, Navvrat Rao, Shreedhar Shreeshail Kodate, Gayatri Srujana Banda, Arko Sarkar, Abhinav Khanna, Rajarshee Das, Umesh Kanala, Siddarth Khandelwal, Kumar Aman, Aish Dubey, Kaustubh Beedkar, Arjun Jain
  - Publish Date: 2026.09.26
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - CausalDriveBench is an evaluation framework grounded in Pearl's Causal Hierarchy that tests causal reasoning in driving-specific VLAs through structured visual question answering and alternative-trajectory prediction.
    - It constructs causal scene graphs over nuScenes to distinguish causally active, dormant, and distractor entities, covering all four rungs of PCH and containing 7,285 verified causal QA pairs and 1,000 counterfactual trajectories.
    - Evaluating 10 driving-specific VLAs and 3 general-purpose VLMs shows that causal QA accuracy remains limited, driving fine-tuning incurs variable costs on causal QA, and causal QA and trajectory accuracy are statistically uncorrelated across models.

- [DriveHierarchy: A Benchmark for Diagnosing VLM Driving Capabilities from Open-Loop Understanding to Closed-Loop Execution](https://arxiv.org/abs/2609.31814)
  - Chengkai Xu, Jiaqi Liu, Yicheng Guo, Peng Hang, Jian Sun
  - Publish Date: 2026.09.25
  - Code: [DriveHierarchy](https://github.com/PerfectXu88/DriveHierarchy)
  - Task: Evaluation
  - Summary：
    - DriveHierarchy is a hierarchical benchmark that organizes VLM-based autonomous driving into four ranks: perceptual grounding, contextual memory, mental reasoning, and closed-loop execution.
    - It integrates multiple open-source autonomous-driving datasets into a unified open-loop benchmark with 76,798 question-answer pairs over 84,279 frames, and develops a closed-loop simulation platform with 100 interactive scenarios.
    - Experiments on 15 VLMs show that DriveHierarchy captures structured non-redundant capability variation, relates open-loop understanding to closed-loop driving, and provides a practical basis for diagnosis and benchmark-guided optimization.

- [Evaluation Is All You Need for Multi-Modal Autonomous Driving](https://arxiv.org/abs/2609.30818)
  - Zeyu He, Shiqi Liu, Ke Chen, Yun Yan, Jinzi Wu, Dianqiao Lei, Sirui Wang, ShuRui Peng, Tao Chen, Zhuo Huang, Yu Wu, Yadong Shao, Zhichao Li, Ke Sun, Yang Guan, Keqiang Li, Shengbo Eben Li
  - Publish Date: 2026.09.25
  - Task: Evaluation
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - iDriveVLA is a multi-modal planning framework that improves the candidate trajectory space while enabling reliable and context-aware trajectory evaluation.
    - It introduces a unified trajectory evaluator with a Safety-aware Scorer for quality and risk estimation and a VLM-guided Modulator for scene-adaptive criterion weighting.
    - An oracle-aligned progressive training strategy combines candidate imitation pretraining, candidate space refinement, and semantic ranking alignment, achieving 94.95 PDMS on NAVSIM v1 and surpassing human-expert reference.

- [WALT: Learning World-Model-Aligned Latent Trajectories for Autonomous Driving](https://arxiv.org/abs/2609.30436)
  - Mingkai Jia, Jiaxin Guo, Zhijian Shu, Jiawei Xu, Mingxiao Li, Jintao Cheng, Ping Tan, Wei Yin
  - Publish Date: 2026.09.24
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - WALT learns a compact generative trajectory latent space by transferring information from a frozen pretrained driving world model, aligning raw waypoints with action-relevant semantics without modifying the world model.
    - It uses a dual-branch trajectory autoencoder and systematically studies JEPA-based latent learning and REPA-style feature alignment for trajectory-only representation learning.
    - On NAVSIM, WALT improves PDMS from 89.4 to 89.8 on NAVSIMv1 and EPDMS from 87.3 to 87.9 on NAVSIMv2 while reducing trajectory planner FLOPs by 30.5%.

- [Sim-to-Real Aware End-to-End Learning Environment for Micromobility](https://arxiv.org/abs/2609.28969)
  - Shouma Amano, Takuya Azumi
  - Publish Date: 2026.09.24
  - Task: End-to-End
  - Summary：
    - Proposes a sim-to-real-aware, vehicle-specific end-to-end learning environment for the WHILL Model CR on AWSIM and ROS 2.
    - Optimizes physical parameters via Bayesian optimization using real-world data to reduce the sim-to-real gap and trajectory errors across various driving scenarios.
    - Introduces a synchronized architecture for stable training of world model-based agents, with a DreamerV3 policy achieving obstacle avoidance and direct sim-to-real transfer to the physical vehicle without fine-tuning.

- [Less Language, More Latents: Annotation-Efficient VLAs for Driving](https://arxiv.org/abs/2609.27747)
  - Alexey Zakharov, Kemal Oksuz, Puneet K. Dokania
  - Publish Date: 2026.09.23
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Introduces Latent Action Driving Annotations (LADA), a three-stage pipeline that transforms abundant unlabelled observation-trajectory pairs into training data for language-conditioned control.
    - Uses a latent action model with a vector-quantised bottleneck to build a compact codebook of high-level vehicle intents, and trains a vision-language translator on a small language-annotated subset.
    - Trains a driving VLA on observation-latent-action pairs over the full unlabelled corpus, achieving 87.98 Driving Score and 70.46% Success Rate on Bench2Drive with fewer than 5% language annotations.

- [NAVSAFE-∞: Benchmarking Closed-Loop Driving Safety in Photorealistic Environments](https://arxiv.org/abs/2609.26618)
  - Yuxin Bao, Hongwei Ruan, Luobin Wang, Seth Z. Zhao, Ziyang Leng, Zihan Zhang, Yu Zeng, Rowan McAllister, Henrik Christensen, Bolei Zhou
  - Publish Date: 2026.09.22
  - Project Page: [NAVSAFE-∞](https://navsafe-vail.github.io/)
  - Task: Evaluation
  - Datasets: [NAVSAFE-∞](https://navsafe-vail.github.io/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary:
    - NAVSAFE-∞ is a photorealistic closed-loop autonomous driving benchmark comprising 280 scenarios across 28 safety-critical event types in four categories, with event-specific success criteria and category-level ability scores.
    - Built on 3D Gaussian Splatting (3DGS) and diffusion-based rendering refinement, it enables realistic policy-environment interactions and systematic evaluation of closed-loop driving safety.
    - Evaluations of 20 E2E driving policies reveal that strong open-loop performance does not reliably translate into closed-loop safety, while passive demonstration perturbation offers limited generalization and open-loop RL fine-tuning can amplify safety failures through reward hacking.

- [ForeDrive: Foresight-Guided End-to-End Autonomous Driving with a Planning-Relevant Latent World Model](https://arxiv.org/abs/2609.26299)
  - Sinuo Wang, Zichong Gu, Yuhan Huang, Wenxin Wen, Xun Yang, Yiqing Zhang, Xingyu Zhang, Ningyu Che, Jie Ling, Qiankun Yu, Wei Liu, Jing Xu, Xinggang Wang
  - Publish Date: 2026.09.22
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ForeDrive learns a planning-relevant latent future representation with a JEPA-style world model and couples it asymmetrically to a Diffusion Transformer (DiT) planner, so that predicted futures act as direct conditioning signals for trajectory generation rather than mere pretraining or auxiliary supervision.
    - The framework uses gated visual fusion, future-status injection, and Trajectory-Adaptive Bias (TAB) to inject future latents as guidance without overriding the current observation, addressing varying future reliability across horizons and the misalignment between BEV trajectories and image tokens.
    - Trained with pure imitation learning and using only the current front-view image as visual input at inference, ForeDrive attains 89.9 PDMS on NAVSIM v1 and 90.0 one-stage EPDMS on NAVSIM v2, without reinforcement learning or an external trajectory scorer.

- [Sometimes You Gotta Run Before You Can Walk: Run-then-Walk Scheduling Strategy for VLM Autonomous Driving](https://arxiv.org/abs/2609.25831)
  - Yuqi Ye, Shangkun Sun, Junhong Lin, Jiayi Zhao, Changhao Peng, Wei Zheng, Guoqing Liu, Tiesong Zhao, Wei Gao
  - Publish Date: 2026.09.22
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Run-then-Walk is a simple yet effective two-stage reward scheduling strategy for GRPO that explicitly separates progress discovery from safety repair, achieving both better performance and faster convergence.
    - The Run phase focuses on progress to escape conservative bias and discover high-progress modes, while the subsequent Walk phase introduces endpoint and safety strategies to repair unsafe behaviors, overcoming the conservatism of Walk-first methods and the unsafe progress-seeking of joint optimization.
    - Validated on NAVSIMv1, NAVSIMv2, Navhard, and nuScenes with various VLM-based planners, demonstrating improved driving performance while requiring 40--50% fewer RL training epochs than baselines.

- [Relationally Grounded Latent World Models for Autonomous Driving](https://arxiv.org/abs/2609.24626)
  - Fabian Schmidt, Markus Enzweiler, Abhinav Valada
  - Publish Date: 2026.09.21
  - Task: Prediction
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Investigates whether traffic scene graphs can serve as privileged semantic supervision for latent world representations in autonomous driving.
    - Constructs actor-centric scene graphs from nuScenes 3D annotations, encodes their serialized relational structure with a frozen text embedding model, and aligns visual latent representations with this semantic target during training.
    - Removes the supervision branch at inference and, on nuScenes, reduces average trajectory L2 error from 0.661 to 0.622 and collision rate from 0.456 to 0.217, outperforming an unstructured caption-style semantic target.

- [PRIME: Perception Feedback with Situational Memory Embeddings in VLA Models](https://arxiv.org/abs/2609.22040)
  - Erik Deinzer, Naya Baslan, Luca Paparusso, Narunas Vaskevicius, Peter Knott, Luigi Palmieri
  - Publish Date: 2026.09.18
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [Think2Drive](https://github.com/Thinklab-SJTU/Think2Drive)
  - Summary：
    - PRIME introduces a learned feedback mechanism that conditions VLA perceptual queries on a novel Situational Memory, enabling intent-driven perceptual attention at minimal computational cost.
    - It aggregates latent representations of past perception, reasoning, navigation goals, and predicted behaviors across an L-step window via cross-attention, adding at most 29.7M parameters (0.41% of the 7.3B-parameter base model).
    - On Bench2Drive, PRIME achieves a state-of-the-art Driving Score of 82.47 (+4.73 over ORION) and a Success Rate of 60.00% (+5.38 pp), the highest reported among published VLAs trained on Think2Drive demonstrations.

- [ZYT-World: A Real-Time Controllable World Model for Closed-Loop Autonomous-Driving Simulation](https://arxiv.org/abs/2609.21712)
  - Boni Hu, Xiong Wei, Haoming Huang, Yong Huang, Chenbo Wang, Yi Yang, Jiancheng Wang, Ruicheng Zhu, Zhimin Yang, Guanglai Liu, Qiaowan Jin, Dongzhuo Wang, Haiwei Kuang, Jiajun Fan, Yue Wu, Jiaxin Wei, Hao Sun, Feihong Yan, Yuyao Zhou, Wei Bi, Kaixuan Wang, Zichao Guo, Xiaozhi Chen
  - Publish Date: 2026.09.18
  - Task: Generation
  - Summary：
    - ZYT-World is a real-time controllable world model that natively generates four fisheye views with field of view > 180° and three pinhole views for closed-loop autonomous-driving simulation.
    - It combines projection-specific Plücker adapters, ego-motion adaptive layer normalization, and a lightweight pixel-aligned layout to control global motion and instance-level traffic participants and signals.
    - A distillation pipeline converts a 40-step bidirectional teacher into a one-step per-latent streaming generator, while TinyVAE, W8A8 quantization, and RigCritic enable over 90% PSNR/SSIM retention and 107.7× faster generation.

- [Astronex-World 1.0: Real-Time Interactive World Model Foundation](https://arxiv.org/abs/2609.20034)
  - Xin Zhou, Cong Miao
  - Publish Date: 2026.09.17
  - Task: Prediction
  - Summary：
    - Astronex-World 1.0 is an open controllable video world-model foundation that predicts future visual states from text prompts or initial observations under frame-aligned camera trajectories, continuous actions, and an embodiment identifier, and accepts text events inserted at specified rollout positions.
    - The family includes a bidirectional full-context generation model and a causal model with block-causal attention and cross-block KV caching for persistent generation, both built on the Wan2.2-TI2V-5B prior; PRoPE injects camera intrinsics/extrinsics while a 64-dimensional action stream modulates every Transformer layer.
    - A five-stage training path develops bidirectional camera and action control, converts the backbone to block-causal generation, distills a few-step student, restores mixed-domain dynamics, and applies asymmetric DMD/DMD2 distribution matching; the causal model generates 832x480 video at 24 fps and streams in real time on one NVIDIA L20, scoring 73.5 on WBench Navi and 70.0 on WBench Full.

- [REARL: A Closed-loop Autonomous Driving Simulation Enhancement Framework with Real Traffic Data and Large Language Models](https://arxiv.org/abs/2609.19903)
  - Xiaojun Bi, Jun Jiang, Yiwen Sun, Quanyi Ou, Yizhi Ma, Ke Cheng, Mingjie Bi, Yexin Li, Bowen Du
  - Publish Date: 2026.09.17
  - Task: Planning
  - Datasets: [HighD](https://www.highd-dataset.com/)
  - Summary：
    - REARL is a closed-loop simulation enhancement framework that integrates real traffic data with LLMs, using clustered real traffic data as representative scenarios and a timed sliding-window detector to monitor speed distribution and mean spacing discrepancies.
    - When a metric exceeds a threshold, the LLM adjusts vehicle decision-making; otherwise the existing controller is retained, and the LLM also selects matching real vehicle actions from a traffic snapshot to modulate simulated vehicles.
    - In a controlled HighD highway setting, REARL reduces the Hellinger distance for speed distributions to 0.3067 and the MAPE for mean spacing to 0.8371, while achieving a time headway of 22.8575 and a lane change rate of 0.0708.

- [FIVE-VLA: Fast and EffectIVE Autonomous Driving with Recurrent Action Memory](https://arxiv.org/abs/2609.18623)
  - Kemal Oksuz, Alexandru Buburuzan, Yuhan Yao, Puneet K. Dokania
  - Publisher: Five AI, University of Oxford
  - Publish Date: 2026.09.16
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [NVIDIA Physical AI AV Dataset](https://developer.nvidia.com/physical-ai-av-dataset)
  - Summary：
    - FIVE-VLA introduces an efficient vision encoder that processes 448×896 images with only 98 tokens (over 5× fewer than existing approaches) and bypasses text generation for single-pass trajectory prediction.
    - It proposes Recurrent Action Memory (RAM), a lightweight module that conditions action prediction on previous action tokens to provide temporal context for manoeuvres such as overtaking and emergency braking.
    - With 641M parameters, FIVE-VLA achieves ~10% more routes without traffic rule infractions than the previous state-of-the-art VLA on Bench2Drive, reduces collision-violation rates on the NVIDIA Physical AI AV dataset, and runs at ~30 fps on an A100 and ~4 fps on a T4 (8–30× speedup).

- [RAF-VLA: Representation Alignment with the Future for End-to-End Autonomous Driving](https://arxiv.org/abs/2609.17728)
  - Dogun Kim, Yongjae Lee, Joonhee Lim, Yeina Lee, Junhyeok Park, Moogeun Park, Dongsuk Kum
  - Publish Date: 2026.09.15
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - RAF-VLA (Representation Alignment with the Future) is a VLA-based autonomous driving framework that aligns the policy's hidden states with future-frame representations from a pretrained world encoder, avoiding explicit future generation.
    - It employs Future-Aligned Supervised Fine-Tuning, a straightforward regularization that shapes planning-relevant internal representations while learning driving actions, eliminating the training burden and inference latency of world modeling.
    - Experiments on the NAVSIM benchmark show competitive planning performance against state-of-the-art VLA planners with substantially fewer training samples, while incurring only 3.8% training overhead and negligible 1 ms inference overhead.

- [EditWM: Event-Decomposed World Modeling with Incremental Correction for End-to-End Autonomous Driving](https://arxiv.org/abs/2609.22317)
  - Junjie Yang, Qingwei Zeng, Youyou Li, Zicheng Ding, Ziyi Shi, Shuqi Shen, Hongliang Lu, Hai Yang
  - Publish Date: 2026.09.15
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - EditWM decomposes future prediction into normal evolution and event-driven incremental correction in compact visual feature space.
    - It freezes a trajectory-conditioned normal predictor and trains a correction decoder with a learned gate to produce bounded feature updates, using corrected future features for candidate-specific trajectory scoring.
    - Evaluated on all 12,146 NAVSIM navtest scenes, it reduces future-feature MSE by 5.35% over Normal with improvements in 83.54% of scenes and achieves 91.05 EPDMS.

- [GRAVA: Grounded Reasoning-to-Action Representation and Learning for Autonomous Driving](https://arxiv.org/abs/2609.15169)
  - Xiao Liu, Haoyu Li, Jianghao Leng, Lin Wang, Chao Sun
  - Publish Date: 2026.09.14
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - GRAVA is a framework built around Grounded Reasoning-to-Action (GRA), unifying grounding, reasoning, and action generation in a single autoregressive stream.
    - It introduces an agentic GRA data construction pipeline that combines forward scene grounding with backward trajectory anchoring to build GR-NavSim with 2.2M grounded question-answer pairs and 70K GRA reasoning traces.
    - A progressive training strategy pre-trains grounded cognition, establishes the reasoning-to-action interface through imitation, and improves driving behavior via reinforcement learning; GRAVA-8B achieves state-of-the-art performance among purely autoregressive driving models on the full NAVSIM benchmark and improves long-tail key-object compliance and Closed-loop Driving Score by 19.3% and 20.5% over action-only prediction.

- [READ: Learning Risk-Informed Fields for End-to-End Autonomous Driving](https://arxiv.org/abs/2609.12371)
  - Zhiyuan Liu, Yuanxin Tian, Zehong Ke, Jinhao Li, Hao Cheng, Zhenhua Xu, Wenhao Yu, Jianqiang Wang
  - Publish Date: 2026.09.11
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - READ learns an explicit, planning-aligned risk representation from complementary geometric and behavioral constraints for end-to-end autonomous driving.
    - It instantiates this representation as a continuous spatiotemporal field, enabling differentiable queries along candidate trajectories for trajectory evaluation and refinement.
    - READ integrates with both end-to-end planners and Vision-Language-Action models, showing consistent gains on NAVSIM and competitive results on NAVSIM v2.

- [PlannerForge: LLM Agents for Scenario-Based Testing of Motion Planners in Autonomous Driving](https://arxiv.org/abs/2609.08965)
  - Yuan Gao, Sebastian Müller, Mattia Piccinini, Marc Kaufeld, Yuchen Zhang, Finn Rasmus Schäfer, Qunying Song, Johannes Betz
  - Publish Date: 2026.09.08
  - Task: Planning
  - Summary：
    - PlannerForge is a unified LLM-agent framework that extends all scenario-based testing stages for ADSs, from Scenario Generation to ADS Assessment, and adds ADS Enhancement and ADS Benchmarking.
    - It evaluates 10 off-the-shelf LLMs across Generation, Selection, Modification, Module Routing, Planner Testing, and Enhancement under 5 prompt conditions, with best-per-task scores ranging from 0.88 to 1.00; open-source 20-35B models match commercial APIs on most tasks.
    - End-to-end chaining retains 83% / 78% of seed queries (commercial / open), outperforms Scenario Factory 2.0 on natural-language generation and BM25/From-Words-to-Collisions on selection and physically valid edits, and at N=400 cost-tuning lifts planner success from 50.4% to 70.2% while cutting collisions from 19.0% to 8.4%.

- [Drive by Hindsight and Foresight: Tool-Grounded Synergistic Reasoning over Hierarchical Memory for Autonomous Driving](https://arxiv.org/abs/2609.08217)
  - Baojie Chen, Zijun Jia, Jing Zhong
  - Publish Date: 2026.09.08
  - Task: Reasoning
  - Summary：
    - Introduces a synergistic framework that tightly couples hierarchical memory with proactive tool invocation in a closed reasoning loop for autonomous driving, addressing hallucination, weak spatio-temporal perception, and limited generalization in VLMs.
    - Proposes Hierarchical Driving Memory with scene-level short-term memory for dynamic scene state and evolving long-term memory for reusable experience and tool strategies, plus a Memory-Tool Synergistic Reasoning Framework for adaptive tool invocation and offline consolidation.
    - Uses verified memory-tool trajectories from multi-step teacher rollout for SFT and GRPO training; the 7B model achieves 80.03 overall reasoning score and 79.09% MCQ accuracy on DriveLMM-o1, surpassing the strongest baseline by 7.74 MCQ points, with ablations validating short-term memory (+24.2 STSBench accuracy) and long-term memory consolidation (+3.57 MCQ with frozen parameters).

- [CoLMIN: LLM-based Multi-Decision Path Negotiation for Cooperative Autonomous Driving](https://arxiv.org/abs/2609.04807)
  - Zhe Huang, Zhaoxin Fan, Shuo Wang, Wenjun Wu, Xuan Zhao, Min Liu
  - Publish Date: 2026.09.04
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - CoLMIN is an LLM-based multi-decision path negotiation framework for cooperative autonomous driving, achieving stable decision consensus through multi-decision path negotiation and reflective reasoning.
    - It consists of three key components: an LLM-based Multi-Intent Negotiation module (LMin), an Evaluation-based Shallow Reflection Module (ESRM), and an LLM-based Deep Reflection Module (LDRM).
    - Experimental results in the CARLA simulation environment demonstrate that CoLMIN significantly outperforms existing methods in challenging interactive driving scenarios.

- [Continuous Actions from Discrete Minds: Latent-Aligned Planning for End-to-End Autonomous Driving](https://arxiv.org/abs/2609.04070)
  - Ruoyu Yao, Yusen Xie, Qingzhao Liu, Pei Liu, Zewei Yang, Yipeng Zhu, Xiaolong Wang, Jun Ma
  - Publish Date: 2026.09.03
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - LaPla is a unified Vision-Language-Action framework with latent-aligned planning that grounds semantic understanding in precise motion execution for end-to-end autonomous driving.
    - It uses a residual VQ-VAE action tokenizer and repurposes the representation as a physical prior, projecting hidden states into a pretrained VQ-VAE latent space to avoid quantization errors and bypass autoregressive generation.
    - LaPla reduces long-horizon L2 error by 15.52% on nuScenes and improves closed-loop success rate by 33.34 percentage points on NVIDIA AlpaSim with significantly reduced inference latency.

- [SV-WAM: An Efficient Surround-View World-Action Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2609.03602)
  - Jinyang Wang, Shiwei Li, Junjian Wang, Zhiqiang Deng, Jianbin Gao, Yihang Zhao, Liu Liu, Yongjia Zhao, Jinlong Chen, Huirui Xu, Yifeng Pan, Kangwei Liu, Fan Ren, Ji Tao, Minghao Yang
  - Publish Date: 2026.09.03
  - Task: Planning
  - Datasets: [NAVSIMv2](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - SV-WAM is an efficient surround-view world-action model that preserves full six-camera observations while using future-video prediction as dense training supervision rather than as an inference-time output.
    - It introduces an action-centered causal mask for joint action-video denoising, enabling the video branch to be discarded at deployment for efficient action-only planning.
    - A differentiable drivable-area compliance regularizer improves planning safety and boundary awareness, and experiments on NAVSIMv2 and nuScenes show state-of-the-art planning with low inference latency and competitive zero-shot transfer.

- [Drive-HWM: Hierarchical World Models for Dynamic-Latent Guided Autonomous Driving](https://arxiv.org/abs/2609.03572)
  - Zhaoxin Fan, Tianbao Zhang, Wenjun Wu, Xiaofeng Wang, Yeying Jin, Jian Zhao, Zheng Zhu, Shuicheng Yan
  - Publish Date: 2026.09.03
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Drive-HWM is a hierarchical slow–fast world modeling framework for autonomous driving that organizes future representation prediction and action generation at complementary temporal scales.
    - It introduces Dynamic-Aware Latents learned through optical-flow prediction to model driving motion dynamics; the slow world model predicts multi-step future representations, while the fast model jointly predicts the next frame and immediate action guided by these representations.
    - Extensive experiments on NAVSIM v1 and v2 demonstrate strong driving performance, and ablations validate the hierarchical slow–fast design, dynamics-aware future representations, and joint next-frame and action prediction.

- [Long-Horizon Consistent and Interaction-Aware World Models for Multi-Style End-to-End Driving](https://arxiv.org/abs/2609.03225)
  - Yuxuan Han, Kunyuan Wu, Liyunong Yang, Zilu Wang, Cansen Jiang, Yi Xiao, Liang Hu
  - Publish Date: 2026.09.03
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - StyleDrive, a world-model-based learning framework for end-to-end autonomous driving that jointly enforces long-horizon consistency, explicitly disentangles interactive traffic states, and supports multi-style policy optimization.
    - Introduces temporal consistency regularization with gated cross-attention, an explicit state disentanglement module separating ego-relevant from ego-irrelevant interactive states, and Group Relative Policy Optimization for multi-style driving without retraining.
    - Achieves 88.44 driving score (+17.08) and 66.82 success rate (+16.58) on Bench2Drive, and demonstrates promising sim-to-real transfer on a real automated guided vehicle platform.

- [From Proxy Learning to Driving Decisions: A Transfer-Based Framework for Evaluating Future-Aware Autonomous Driving Planners](https://arxiv.org/abs/2609.02688)
  - Yikai Wu
  - Publish Date: 2026.09.02
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes the Proxy-to-Decision Transfer (PDT) Framework, an analysis framework for evaluating when learned future information supports a reliable driving-performance improvement claim.
    - Introduces a Decision-Transfer Decomposition Module for localizing value loss and a Reliability-Constrained Validation Module for requiring exact pairing, meaningful effect, scale-expanded confirmation, safety non-compensation, sequential comparability, and family-level robustness.
    - Evaluates a future-aware planner on NAVSIM-v1, showing proxy BCE improves while held selected PDM decreases, subset gains fail scale and support intervals, and none of 432 screened configurations passes the robustness gate.

- [Towards Zero-Shot Transfer Across Embodiments For Driving VLAs](https://arxiv.org/abs/2609.02341)
  - Caio Azevedo, Stefano Sabatini, Sascha Hornauer, Fabien Moutarde
  - Publish Date: 2026.09.02
  - Task: End-to-End
  - Summary：
    - Studies multi-dataset training for driving VLAs and proposes BEV-Forcing, an auxiliary objective that transfers ground-plane object-layout information from a specialized Bird's-Eye-View model into the VLA backbone.
    - Shows that BEV-Forcing can improve both in-distribution and out-of-distribution performance when training on a small number of camera rigs.
    - Finds that benefits of the auxiliary task diminish as the number of training embodiments increases, motivating evaluation that accounts for data scaling.

- [CrashDiffuser: VLM-Guided Collision Intent Reasoning for Fine-Grained Safety-Critical Traffic Scenario Generation](https://arxiv.org/abs/2609.02270)
  - Shucheng Zhang, Yuang Zhang, Bingzhang Wang, Muhammad Monjurul Karim, Kehua Chen, Yinhai Wang
  - Publish Date: 2026.09.02
  - Task: Generation
  - Datasets: [WOMD](https://waymo.com/open/)
  - Summary：
    - CrashDiffuser is a closed-loop VLM-guided diffusion framework for fine-grained safety-critical traffic scenario generation, decoupling semantic collision reasoning from continuous trajectory synthesis.
    - It uses a hierarchical collision-intent interface from the requested target contact region, where the VLM extracts reusable scene-level context and predicts structured action tuples to condition a diffusion model for executable adversarial trajectories.
    - On WOMD-derived closed-loop scenarios, it achieves 50.33% single-attempt and 67.98% three-attempt target-collision rates, 40.05% contact-region control success, and competitive trajectory naturalness.

- [CoLT-Drive: Counterfactual Long-Tail Benchmarking and Knowledge-Preserving Adaptation for Driving Affordance Prediction](https://arxiv.org/abs/2609.00242)
  - Zhengxu Tang, Guofeng Cui, Ziyu Gong, Xiaozhou Zhang, Ruifeng Deng, Chengzhi Qi, Ke Chen, Sachin Patil, Tianjun Xiao, Langechuan Liu, Pichao Wang
  - Publish Date: 2026.08.31
  - Code: [CoLT-Drive](https://github.com/tangzhengxu/CoLT-Drive)
  - Task: Prediction
  - Datasets: [CoLT-Drive](https://huggingface.co/datasets/tangzx2024/CoLT-Drive)
  - Summary：
    - CoLT-Drive, a 3,536-sample counterfactual long-tail benchmark for decision-level driving affordance prediction that inserts rare objects into otherwise fixed driving scenes and measures whether models predict acceptable longitudinal--lateral meta-action pairs.
    - KPA, a knowledge-preserving adaptation framework combining structured perception-to-decision prompting, SLERP-based expert merging, and RegMoE, a regime-aware LoRA mixture-of-experts module.
    - KPA achieves 60.8% pair accuracy on CoLT-Drive, outperforming the pretrained Qwen3-VL-2B baseline (50.3%) and LoRA SFT (32.4%) while maintaining competitive in-domain accuracy.

- [Qwen-Drive-1.0: An Initial Step towards a Vision-Language Foundation Model for Autonomous Driving](https://arxiv.org/abs/2609.00111)
  - Xin Zhou, Zongchuang Zhao, Zhibo Yang, Mingsheng Li, Humen Zhong, Shuai Bai, Du Chu, Ruizhe Chen, Zhaohai Li, Jun Tang, Qiuyue Wang, Mingkun Yang, Jiazhao Zhang, Dayiheng Liu, Dingkang Liang, Xiang Bai
  - Publish Date: 2026.08.31
  - Task: Planning
  - Summary：
    - Qwen-Drive-1.0 is an initial vision-language foundation model for autonomous driving that unifies 3D perception, visual question answering, and motion planning within a single framework.
    - It integrates an external BEV perception head for 3D object detection, semantic occupancy prediction, and BEV map segmentation, providing an explicit and inspectable interface to 3D scene structure.
    - A Planning Expert generates future ego trajectories from shared VLM representations, while a staged training recipe combines driving supervision with general-purpose vision-language data to preserve broad visual understanding and instruction-following capabilities.

- [Rethinking Language's Role in Efficient VLA for Autonomous Vehicles: Toward Smarter, Trustworthy Driving](https://arxiv.org/abs/2608.30144)
  - Tongfei Guo, Lili Su
  - Publish Date: 2026.08.31
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Reframes language's role in efficient Vision-Language-Action (VLA) models for autonomous driving by introducing the Language Residue taxonomy (L1–L4) based on inference-time use of language.
    - Reviews representative methods across deployment axes (latency, parameters, memory, FLOPs, tokens) and analyzes them on open- and closed-loop driving benchmarks such as nuScenes, NAVSIM, and Bench2Drive.
    - Traces how efficient NLP/LLM methods are adapted to autonomous driving, identifying constraints and motivations, with a continuously updated repository to be available on GitHub.

- [Self-Aware Active Learning Enables Continual Improvement in Autonomous Driving](https://arxiv.org/abs/2608.29772)
  - Dong Hu, Chao Huang, Carman K. M. Lee, Dimitrios Kanoulas
  - Publish Date: 2026.08.30
  - Task: Planning
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary：
    - SAGE is an active learning framework for post-training adaptation in autonomous driving that uses a predictive world model to generate fear and curiosity signals.
    - Fear estimates short-horizon predictive risk and model uncertainty, while curiosity measures novelty through prediction error and adaptively calibrates the intervention threshold; when fear exceeds it, control transfers to an expert or fallback policy for focused imitation learning.
    - Evaluated in simulated route-transfer tasks, Waymo-based logged driving, CARLA occlusion hazards, and real-world mobile robot navigation, SAGE improves robustness, reduces safety violations, and maintains task performance.

- [GeoWAM: Visual Geometry World Action Models for Autonomous Driving](https://arxiv.org/abs/2608.23486)
  - Yiren Lu, Xin Ye, Jiaming Liu, Philip Jacobson, Jin Yao, Yi-chung Chen, Liam Merino, Dhruva Dixith Kurra, Min Cai, Tom Lampo, Yu Yin, Danhua Guo, Burhan Yaman
  - Publish Date: 2026.08.24
  - Task: Planning
  - Summary：
    - GeoWAM introduces a visual geometry world action model for autonomous driving that uses point-cloud geometry as a more natural state space than pixels.
    - The model is pretrained to forecast future scene geometry, learning representations that jointly encode spatial structure and temporal evolution.
    - A geometry-conditioned action head leverages these learned geometric dynamics to predict future ego trajectories, yielding stronger driving policies than image-based alternatives in open-loop and closed-loop evaluations.

- [MomADv2: Reliable Temporal Memory for End-to-End Autonomous Driving](https://arxiv.org/abs/2608.23405)
  - Ziying Song, Shengkai Zhang, Lin Liu, Peiliang Wu, Lei Yang, Dongyang Xu, Bin Sun, Li Wang, Shaoqing Xu, Caiyan Jia, Yadan Luo
  - Publish Date: 2026.08.24
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes MomADv2, a reliable state-space memory framework for long-horizon end-to-end autonomous driving that addresses command-inconsistent memory.
    - Introduces a Selective State-Space Planning Memory Query Module to filter historical planning queries and a Flow-Matching Trajectory Residual Refiner for fine-grained trajectory refinement.
    - Experiments on NAVSIM, Bench2Drive, and nuScenes show improved planning consistency and a 15.6% reduction in average collision rate over MomAD under 6-second planning.

- [Roadside-Cooperative Autonomous Driving: From Data Platform to Vision-Language End-to-End Reasoning](https://arxiv.org/abs/2608.21032)
  - Yitao Xu, Tong Wu, Yiyan Wu, Guoji Xu, Yanbo Jiang, Jiahao Wang, Zehong Ke, Junkai Jiang, Fang Zhang, Jianqiang Wang
  - Publish Date: 2026.08.21
  - Task: End-to-End
  - Summary：
    - Introduces V2XBench, a V2X simulation platform with synchronized ego-roadside sensing and closed-loop evaluation, and Chat-V2XBench, a progressively structured VQA dataset for cooperative reasoning.
    - Proposes AURORA, an end-to-end cooperative driving framework with dual-view perception and a Query-level Cross-View Query Alignment and Fusion (CQAF) module to align ego and roadside viewpoints.
    - Achieves state-of-the-art closed-loop performance on V2XBench in heavily occluded scenarios, with 98.21% Route Completion and 76.02 Driving Score at low roadside communication bandwidth.

- [WA-JEPA: Rethinking the Video JEPA Paradigm for World-Action Modeling in Autonomous Driving](https://arxiv.org/abs/2608.20974)
  - Xinlin Wang, Yujiao Xiang, Yuheng Zhou, Jingqi Wang, Minqing Huang, Jiajie Huang, Dongxu Wei, Tingguang Zhou, Xiyang Wang, Gong Chen, Zhi Xu, Feiyang Tan, Hangning Zhou, Mu Yang
  - Publish Date: 2026.08.21
  - Code: [WA-JEPA](https://github.com/AFARI-Research/WA-JEPA)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - WA-JEPA is a V-JEPA-native world-action model designed for autonomous driving planning, rethinking the V-JEPA paradigm to overcome its limitations with random-mask completion and deterministic regression.
    - It employs hybrid future-masked pre-training and conditional flow matching over latent futures, and introduces a joint future-action predictor that denoises future scene tokens and ego trajectories together in a unified spatiotemporal latent space.
    - Pre-trained on nuPlan videos and fine-tuned on NAVSIM, WA-JEPA achieves 91.7 EPDMS on NAVSIM-v2 and attains the best HD-Score of 0.4462 on HUGSIM without HUGSIM-specific fine-tuning.

- [A Collaborative Multi-Modality Interaction for VLA-based End-to-End Autonomous Driving](https://arxiv.org/abs/2608.20890)
  - Jingtao Sun, Xiaohai He, Yike Zhang, Dong Huang, Yaonan Wang, Ajmal Mian, Mike Zheng Shou
  - Publish Date: 2026.08.21
  - Task: Planning
  - Summary：
    - Proposes a robust VLA-based end-to-end autonomous driving system that combines multi-modality interaction with multi-trajectory planning and optimization for more reliable, interpretable, and safer driving decisions.
    - Introduces three core components: Affinity-Guided Optimal Transport for main-auxiliary modality two-way interaction; Distribution-Consistent Modality Transfer for heterogeneous modality distribution transfer and cross-modal interaction; and Multi-modal Multi-Trajectory Planning with Perception-Oriented Trajectory Refinement.
    - Experimental results on open-loop and closed-loop datasets demonstrate improvements in safety, long-horizon driving reasoning, and road scene perception over existing driving systems.

- [Multi-Agent Orchestration with the Common-Sense Reasoning Capabilities of LLMs for Autonomous Driving](https://arxiv.org/abs/2608.20129)
  - Mehdi Azarafza, Faezeh Pasandideh, Ali Ehteshami Bejnordi, Stefan Henkler, Achim Rettberg
  - Publish Date: 2026.08.20
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes a hybrid multi-agent orchestration framework that uses LLM common-sense reasoning to coordinate PPO-trained reinforcement learning and PID control for autonomous driving.
    - Applies LLM reasoning iteratively to refine the RL reward function for dynamic driving environments, evaluated in highly randomized CARLA scenarios while retaining structured control and safety mechanisms.

- [Planning-Oriented End-to-End Autonomous Driving: Architectures, Evaluation, and Emerging Paradigms](https://arxiv.org/abs/2608.20111)
  - Yanchen Guan, Xingcheng Liu, Bin Rao, Chengyue Wang, Guofa Li, Yunjian Li, Lishengsa Yue, Zhiyong Cui, Chengzhong Xu, Zhenning Li
  - Publish Date: 2026.08.20
  - Task: Planning
  - Summary：
    - Reviews the transition from camera-to-control regression to planning-oriented end-to-end autonomous driving, covering behavior cloning, conditional imitation learning, privileged distillation, BEV and vectorized planning, unified perception-prediction-planning architectures, world-model-based planners, and vision-language-action systems.
    - Organizes existing methods along four axes: input representation, planning output, supervision signal, and evaluation protocol, and examines the benchmark shift from open-loop trajectory matching to closed-loop simulation, non-reactive real-log evaluation, long-tail testing, and human-preference-aware metrics.
    - Argues that architectural progress requires benchmark-consistent evaluation and identifies open challenges in uncertainty-aware planning, learner-expert mismatch, runtime safety assurance, language-action grounding, world-model validation, and reproducible benchmarking.

- [DA-WAM: Decision-Aligned Future Latents for Driving World Models](https://arxiv.org/abs/2608.19085)
  - Ruiguo Zhong, Benshan Ma, Xiaolong Chen, Lang Zhang, Mingyue Feng, Yaonong Wang, Pei Liu, Jun Ma
  - Publish Date: 2026.08.19
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DA-WAM is a framework that unifies predictive representation learning, action-conditioned future modeling, and trajectory scoring under a single decision-making objective for autonomous driving.
    - It maintains predictive supervision throughout planner optimization via an online encoder and a stable momentum target, allowing future representations to co-evolve with the driving task.
    - An action-conditioned predictor generates a distinct future latent state per trajectory candidate, which is evaluated by a future-latent-conditioned factorized scorer with supervision from expert-matched trajectories and safety-critical hard negatives.
    - Extensive experiments on NAVSIM-v1 and NAVSIM-v2 demonstrate state-of-the-art performance.

- [GAPL: Grounded Action-effect Policy Learning for LLM-Based Trajectory Planning](https://arxiv.org/abs/2608.18254)
  - Zhihong Cui, Hengyu Liu, Zhangkai Wu, Yushuai Li, Tianyi Li, Peiyuan Guan, Amir Taherkordi, Tor Skeie
  - Publish Date: 2026.08.18
  - Task: Planning
  - Datasets: [Highway-env](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary：
    - GAPL is a unified framework for LLM-based trajectory planning that integrates LLM-based effect estimation, simulation-based effect grounding, and policy optimization into a closed-loop system.
    - It consists of an LLM-based Effect Evaluator for structured multi-dimensional action-effect estimation, a Simulation-based Effect Grounder for dynamics-consistent effects, and an Effect-Aware Decision Maker that distills effect estimates to guide PPO-based policy learning.
    - Experiments on four Highway-env scenarios show consistent improvements over baselines, with average reductions in collision rate, ADE, and FDE of 0.76, 0.86, and 2.00, and an average reward gain of 1.44.

- [Plug-and-Play Traffic Element Awareness for End-to-End Autonomous Driving](https://arxiv.org/abs/2608.18035)
  - Zongzheng Zhang, Jijun Wang, Saining Zhang, Shuo Wang, Yiru Wang, Hai Yang, Yang Chen, Yuwen Heng, Hao Sun, Anqing Jiang, Hao Zhao
  - Publish Date: 2026.08.18
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM-v1/NAVSIM-v2](https://github.com/autonomousvision/navsim), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Presents the first systematic investigation of traffic element awareness for end-to-end autonomous driving.
    - Constructs a unified research infrastructure by augmenting multiple public driving datasets with comprehensive traffic-element annotations.
    - Introduces a minimal plug-and-play integration design that consistently improves driving performance across modern paradigms and datasets, establishing a new state of the art on NAVSIM-v2.

- [Geo-VLA: Geometry-Aware Vision-Language-Action Planning via Internalization of Map Semantics](https://arxiv.org/abs/2608.21440)
  - Ran Chen, Jiaxing Ren, Zhikun Zhang, Yunhao Hou, Junbao Zhuo, Bochao Zou
  - Publish Date: 2026.08.18
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Geo-VLA is a plug-and-play framework that enhances VLA models by learning geometry-aware visual representations, internalizing geometric map semantics during training while requiring no HD maps or additional lane information at inference.
    - Introduces Geo-QA, a geometry-focused question-answering dataset that injects road geometry into vision-language representations through contrastive learning and instruction tuning.
    - Achieves 92.1 PDMS on NAVSIM v1 and establishes a new state-of-the-art among single-camera VLA planners.

- [DriveCache: Action-Aware Caching for Driving World Model Inference](https://arxiv.org/abs/2608.16354)
  - Jianchun Yang, Jian Liang, Xianda Guo, Pinhan Fu, Yanlun Peng, Conglang Zhang, Wenke Huang, Mang Ye
  - Publish Date: 2026.08.17
  - Task: Prediction
  - Summary：
    - DriveCache is a training-free, action-aware caching controller for driving world model inference that uses planned motion to allocate feature reuse across scenes.
    - It uses dynamic programming to place reuse across denoising steps under a calibrated response budget, with a causal drift check to refresh features and replan when generation departs from calibration.
    - Across three generator configurations, DriveCache improves the overall fidelity-efficiency trade-off over evaluated cache methods; code will be publicly available.

- [Risk-Adaptive Edge--Cloud Visual Reasoning for Communication-Efficient Autonomous Driving](https://arxiv.org/abs/2608.14991)
  - Meng Ma, Shuyang Li, Naigang Wang, Ruimin Ke
  - Publish Date: 2026.08.15
  - Task: Planning
  - Summary：
    - Presents a risk-adaptive edge–cloud architecture where onboard traffic assessment triggers selective cloud VLM reasoning, reducing unnecessary visual uploads.
    - Uses an onboard VLM and lightweight detector for temporal traffic and path-relative hazard assessment, while keeping validation, vehicle control, and automatic emergency braking local.
    - In CARLA experiments, matches periodic cloud access success while reducing cloud requests by 54.1% and fewer AEB activations, and continues reducing cloud traffic across emulated network profiles.

- [SSP: An Event-Matched Syn2Sim2Phy Cross-Domain Evaluation Framework for Autonomous Driving VLA Models](https://arxiv.org/abs/2608.14024)
  - Haojie Feng, Peizhi Zhang, Xinrui Zhang, Zhuoren Li, Junpeng Huang, Xiurong Wang, Dongxiao Yin, Yuxiang Zhang, Junfan Zhu, Lu Xiong
  - Publish Date: 2026.08.14
  - Task: End-to-End
  - Summary：
    - SSP (Synthetic-Simulation-Physical) is an event-matched Syn2Sim2Phy evaluation framework that anchors cross-domain comparison of autonomous driving VLA models to the same safety-critical interaction.
    - It starts from a synthetic long-tail video, builds a validated event specification preserving road topology, participant roles, relative motion, conflict evolution, passing order, response constraints, and event phases, and constructs platform-specific realizations in CARLA and on a closed proving ground with transfer audits.
    - SSP maps heterogeneous outputs from OpenEMMA, LLaViDA, and Alpamayo-R1 into common semantic slots and a 1 s trajectory window to assess output validity, semantic accuracy, critical-interaction recognition, trajectory quality, and risk response; across Cut-in and vulnerable-road-user crossing cases, macro-averaged Integrated VLA Capability Scores are 0.259, 0.291, and 0.325 in Synthetic, Simulation, and Physical domains, respectively.

- [LLM-Assisted Dynamic Threat Analysis for Attacker-Reachable Software Weaknesses in Autonomous Vehicles](https://arxiv.org/abs/2608.13450)
  - Md Wasiul Haque, Sagar Dasgupta, Mizanur Rahman, Md Rayhanur Rahman
  - Publish Date: 2026.08.13
  - Task: Reasoning
  - Summary：
    - Investigates whether large language models (LLMs) can automate dynamic confirmation of attacker-reachable software weaknesses in Autoware, an open-source autonomous-driving stack.
    - Performs compiler-precise static analysis across 185 packages, identifying 1,375 decision rules, 2,274 validation checks, and 482 input-to-safety-output flows, then generates and compiles 3,700 artifact sets using two local open-weight LLMs.
    - Finds that build integration is the primary barrier: 80% of first-shot compilation failures stem from dependency wiring, the reasoning model compiled 64% of harnesses on the first attempt versus 6% for the code-specialized model, and no candidate weakness was dynamically confirmed within budget.

- [FIRE-VLA: Failure-Informed Self-Evolution for Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2608.13395)
  - Hao Dou
  - Publish Date: 2026.08.13
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - FIRE-VLA introduces a failure-informed self-evolution framework for autonomous-driving VLA models, converting low-reward, low-diversity groups into privileged supervision via self-distillation from a frozen round-start copy of the same model, with only the teacher observing the hidden future trajectory.
    - It keeps GRPO active for every group while routing unresolved failures into answer-token supervision conditioned on the student's generated prefix; the updated policy then supplies the next round's teacher without requiring a larger external teacher.
    - Starting from the same Qwen2.5-VL-3B SFT checkpoint, FIRE-VLA retains comparable single-sample planning while reducing G=4 mean L2 from 1.848 to 1.500 m and lowering evaluation-persistent failure prevalence from 13.03% to 11.20% on 6,019 examples from 150 held-out nuScenes scenes.

- [FlashDrive: Flash Vision-Language-Action Inference for Autonomous Driving](https://arxiv.org/abs/2608.12932)
  - Zekai Li, Yihao Liang, Hongfei Zhang, Jian Chen, Yesheng Liang, Zhijian Liu
  - Publish Date: 2026.08.13
  - Task: End-to-End
  - Summary：
    - FlashDrive is an algorithm-system co-design framework that accelerates Vision-Language-Action inference for autonomous driving by simultaneously targeting four bottlenecks: visual encoding, language-model prefill, reasoning token generation, and flow-matching denoising.
    - It exploits algorithmic shortcuts—streaming KV-cache reuse across frames, a non-autoregressive diffusion drafter for speculative decoding, and adaptive step caching guided by the velocity field's structure—layered on CUDA Graph compilation and kernel fusion.
    - Applied to Alpamayo 1.5-10B with W4A8 quantization, FlashDrive cuts end-to-end latency from 717ms to 151ms (4.7x) with essentially unchanged accuracy, raising throughput from 1.4 Hz to 6.6 Hz on a single GPU.

- [BrainWAM: Action-Space Coordination of Semantic Priors and Predictive Dynamics for Autonomous Driving](https://arxiv.org/abs/2608.12854)
  - Bing Zhan, Shuyao Shang, Shuo Lu, Yuan Xu, Zhao Wang, Yida Wang, Xueyang Zhang, Kun Zhan, Jiahao Gu
  - Publish Date: 2026.08.13
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - BrainWAM is a structured action-space coordination framework for autonomous driving that unifies semantic priors from VLA models and predictive dynamics from WAMs by aligning two specialized action-oriented pathways at compact action representations.
    - It addresses the attention-allocation mismatch in naive token-level joint attention, where semantic shortcuts dominate the shared attention space and suppress predictive dynamics.
    - It introduces asynchronous rectified-flow inference with decoupled video and action denoising, achieving state-of-the-art performance on NAVSIM v1 (89.5 PDMS) and NAVSIM v2 (89.6 EPDMS).

- [Do Not Forget the Obvious - RISC: A Risk-Informed Slice-Coverage Protocol for Safe Autonomous Driving](https://arxiv.org/abs/2608.12051)
  - Fabian Hüger
  - Publish Date: 2026.08.12
  - Task: Perception
  - Datasets: [Zenseact Open Dataset](https://zod.zenseact.com/)
  - Summary：
    - RISC (Risk-Informed Slice Coverage) is a practical, model-agnostic protocol for risk-guided stress testing and coverage-qualified evaluation, translating safety concerns into machine-readable risk slices and selecting compact audit sets by risk.
    - The protocol uses lightweight signals to tag candidate data and can optionally leverage an LLM to surface relevant but overlooked conditions during test planning, helping engineers not to forget the obvious.
    - Instantiated for monocular pedestrian perception using 1,000 frames from the Zenseact Open Dataset, image statistics, and a YOLO-based detector proxy, risk-guided selection raises critical failure discovery from 34.0% under random sampling to 98.5%.

- [RiskWorld: Object-Centric Latent World Modeling for Autonomous Driving Risk Identification](https://arxiv.org/abs/2608.21414)
  - Jingzheng Li, Yufei Ge, Qianren Mao, Zhijun Chen, Bing Li, Xingyu Peng, Baochang Zhang, Xianglong Liu
  - Publish Date: 2026.08.12
  - Task: Prediction
  - Summary：
    - RiskWorld is an object-centric latent world model that identifies risk by imagining the evolution of each candidate object relative to the ego vehicle.
    - It combines pretrained predictive video representations with structured ego-object histories, contextualizes observed interactions, and rolls relation-aware object states into the future using RSSM-style latent dynamics.
    - It decodes rollouts into object-level risk scores with auxiliary future-relation and temporal-risk predictions, achieving 63.0% F1 and 2.1% false-alarm rate on RiskBench.

- [XCoT-VLA: Executable Chain-of-Thought for Vision-Language-Action Driving](https://arxiv.org/abs/2608.10976)
  - Foundation Model Team, XPeng Inc
  - Publisher: XPeng Inc
  - Publish Date: 2026.08.11
  - Task: Planning
  - Summary：
    - XCoT-VLA replaces verbose natural-language Chain-of-Thought with compact executable CoT tokens learned from automatically constructed Reason-Action supervision, connecting scene understanding, semantic reasoning, and trajectory generation.
    - The method conditions fixed trajectory queries via shared multimodal self-attention, with deterministic token-function routing applying the Reason FFN to XCoT tokens and the Control FFN to trajectory queries for flow-matching trajectory generation.
    - XCoT Policy Optimization (XCPO) is introduced as an optional refinement extension, and XCoT-VLA reduces longitudinal ADE from 1.645 to 1.323 and lateral FDE from 1.616 to 0.648 using only 2-6 executable XCoT tokens within the real-time planning budget.

- [Multi-View Relational Distillation for Spatial Reasoning with Vision-Language Models](https://arxiv.org/abs/2608.10864)
  - Kiet T. Nguyen, Hanbo Shim, Jinwoo Kim, Seunghoon Hong
  - Publish Date: 2026.08.11
  - Task: Reasoning
  - Summary：
    - MVRD distills patch-wise cosine similarities across views instead of teacher features to improve visual-spatial reasoning while preserving language alignment.
    - It outperforms supervised fine-tuning and feature distillation, approaching feature fusion methods with considerably fewer added parameters and lower latency.
    - MVRD generalizes to 3D scene understanding tasks such as object grounding, dense captioning, and question answering.

- [DriveVLA-M0: Failure-Aware Memory Augmentation for Autonomous Driving](https://arxiv.org/abs/2608.10413)
  - Zebin Xing, Yupeng Zheng, Qiang Chen, Linbo Wang, Yichen Zhang, Pengxuan Yang, Junli Wang, Deheng Qian, Xiaoqing Ye, Junyu Han, Yifeng Pan, Qichao Zhang, Dongbin Zhao
  - Publish Date: 2026.08.11
  - Code: [DriveVLA-M0](https://github.com/ZebinX/DriveVLA-M0)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveVLA-M0 is a retrieval-augmented Vision-Language-Action model with failure-aware latent memory for end-to-end autonomous driving.
    - It constructs a latent memory pool storing failure cases with structured scene representations and expert trajectory labels, and uses a Retrieve Model that decouples static road structure and dynamic agent interactions for structurally grounded retrieval.
    - Retrieved cases are injected at inference via lightweight decoupled LoRA-based test-time training (TTT) for targeted scenario-specific correction without modifying the backbone, achieving 94.1 PDMS on Navtest and 47.0 EPDMS on Navhard with only 26.44 ms TTT backward latency overhead.

- [Dreamer-SAC: Off-Policy Learning in Latent World Models for Sample-Efficient Autonomous Driving](https://arxiv.org/abs/2608.10386)
  - Jiazhuo Li, Linjiang Cao, Qi Liu, Xi Xiong
  - Publish Date: 2026.08.11
  - Task: Planning
  - Summary：
    - Dreamer-SAC integrates a recurrent state-space world model with an off-policy soft actor-critic algorithm trained directly in latent space for sample-efficient autonomous driving.
    - The framework combines real interactions with short-horizon generated trajectories, n-step target estimation, and multi-objective supervision.
    - It outperforms DreamerV3, SAC, and PPO with substantially fewer real environment interactions, and reveals an inverted-U relationship between rollout horizon and policy performance.

- [Chain of Spatial Thoughts: Modality-Agnostic Spatial Grounding for Vision Language Models](https://arxiv.org/abs/2608.10278)
  - Hunter Schofield, Mohammed Elmahgiubi, Mohammad Mahdavian, Richard Shi, Jinjun Shan, Amir Rasouli, Dongfeng Bai
  - Publish Date: 2026.08.10
  - Task: Reasoning
  - Summary：
    - Space Tokens is a lightweight, architecture-agnostic framework that equips VLMs with explicit continuous spatial representations without additional inference-time modules.
    - It distills scene-level 3D geometry and object-centric spatial attributes into continuous latent tokens, enabling their direct incorporation into chain-of-thought reasoning to improve spatial reasoning.
    - Experiments on VSI-Bench improve Qwen3-VL-8B by 4.3% and SenseNova-SI-1.3 by 1.3%, while achieving state-of-the-art performance on object size (79.2%) and room size estimation (75.7%).

- [4D-WAM: 4D Consistent World Modeling for Autonomous Driving](https://arxiv.org/abs/2608.10107)
  - Jiacheng Fu, Yibo Yuan, Meng Tian, Yue Li, Jiangtong Zhu, Jianhua Han, Yueyi Zhang, Jianwu Fang, Jianru Xue, Hang Xu, Zhiwei Xiong
  - Publish Date: 2026.08.10
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - 4D-WAM leverages geometric foundation models for training-time supervision, feeding WAM-predicted future frames into a geometric foundation model and using 4D-aware responses to define a 4D consistency loss, enabling physically consistent 4D scene understanding and prediction without additional inference cost.
    - It identifies an early-decision phenomenon in WAMs and proposes a decision-oriented timestep sampling strategy that emphasizes supervision at early, high-noise stages where driving decisions are primarily formed, further improving trajectory planning.
    - Extensive experiments show that 4D-WAM effectively models 4D consistent scene evolution and achieves state-of-the-art performance on the challenging NAVSIM-v1 and NAVSIM-v2 benchmarks.

- [FactorDrive: Adaptive Multi-Step Reasoning Driven by Planning-Critical Factors for End-to-End Autonomous Driving](https://arxiv.org/abs/2608.09591)
  - Guolei Huang, Tengfei She, Yuxuan Lu, Yao Huang, Yuqi Ye, Yongjun Shen
  - Publish Date: 2026.08.10
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - FactorDrive, an end-to-end autonomous driving framework for adaptive multi-step reasoning driven by planning-critical factors (PCFs), grounding planning reasoning in trajectory-relevant spatial-physical evidence.
    - Introduces PCF-CoT, a chain-of-thought dataset organizing reasoning around scene-specific PCFs so that composition and depth of reasoning paths adapt to different planning demands.
    - Proposes Quality Search-Guided Group Relative Policy Optimization (QS-GRPO), which uses MCTS guided by trajectory-level planning rewards to discover higher-quality reasoning paths and optimizes the policy via GRPO, achieving state-of-the-art planning performance on nuScenes and NAVSIM.

- [DH-VLM: Dual-Horizon Cooperative Latent Reasoning for Autonomous Driving](https://arxiv.org/abs/2608.09333)
  - Ziyi Song, Chen Xia, Hang Yu, Sheng Zhou, Zhisheng Niu
  - Publish Date: 2026.08.10
  - Task: Planning
  - Summary：
    - DH-VLM is a dual-horizon cooperative latent reasoning framework that enables asymmetric semantic cooperation between infrastructure and ego vehicle.
    - It integrates infrastructure-driven latent evolution to refine conditional latents, allowing the ego vehicle to leverage long-range contextual understanding while preserving autonomous local planning.
    - The framework includes a cooperation-oriented QA dataset and achieves state-of-the-art planning performance, reducing L2 error by 14.6%, collision rate by 26.9%, communication cost by 57.3%, and GPU memory usage by 25.5%.

- [CRUISE: Vision-Language Model-Guided Uncertainty-Aware Cross-Modal Sensor Fusion for Robust Autonomous Driving](https://arxiv.org/abs/2608.09202)
  - Junyao Wang, Yulin Xu, Yu Li, Pramod Khargonekar, Mohammad Abdullah Al Faruque
  - Publisher: University of California, Irvine
  - Publish Date: 2026.08.10
  - Task: Perception
  - Summary：
    - CRUISE is a novel uncertainty-aware cross-modal sensor fusion framework for robust autonomous driving.
    - It integrates a vision-language model (VLM)-guided uncertainty quantification module that generates fine-grained, pixel-level uncertainty estimates.
    - A dynamic adaptive mechanism explicitly models cross-modal dependencies to exploit the complementary nature of multi-sensor inputs, improving generalization in out-of-distribution scenarios.

- [UnsDrive: Towards Robust End-to-End Autonomous Driving in Unstructured Scenes](https://arxiv.org/abs/2608.09098)
  - Nanxin Zeng, Ruiqi Song, Xiangyu Guo, Baiyong Ding, Yunfeng Ai
  - Publish Date: 2026.08.10
  - Task: Planning
  - Summary：
    - UnsDrive is an end-to-end planner for unstructured mining scenes that builds an unknown-aware occupancy representation using multi-frame visibility cues and conditions a flow-matching planner to generate multimodal future trajectories.
    - It introduces an occupancy trajectory consistency loss and an uncertainty-aware trajectory scorer to penalize trajectories entering non-traversable or unobserved regions, improving safety under partial observability.
    - The paper also presents MineLoop, a mining-oriented closed-loop simulator, and shows UnsDrive outperforms strong baselines in trajectory accuracy, collision avoidance, and long-horizon driving robustness.

- [SimWAM: A Simple World Action Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2608.07468)
  - Zongchuang Zhao, Xin Zhou, Tianyang Xu, Zhengyang Sun, Kaixuan Zhou, Yu Wu, Honglin Li, Dingkang Liang, Xiang Bai
  - Publisher: Huazhong University of Science and Technology
  - Publish Date: 2026.08.07
  - Code: [SimWAM](https://github.com/H-EmbodVis/SimWAM/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - SimWAM is a simple yet effective World-Action Model that leverages future-video prediction as a training-time supervision signal, co-training a pretrained video expert and a lightweight action expert with joint flow matching.
    - An isolated attention mask keeps action prediction independent of future frames, enabling trajectory prediction without explicit future-frame generation at inference while allowing the video backbone to be replaced and the action expert scaled independently.
    - Reinforcement learning is further applied to optimize a compositional driving reward beyond trajectory imitation, achieving 91.5 PDMS on NAVSIM with substantially lower latency and zero-shot transfer to nuScenes.

- [CMU-Drive and V2V-VLA: Cooperative Multi-agent Unified Driving with Reasoning Benchmark and Vehicle-to-Vehicle Vision-Language-Action Models](https://arxiv.org/abs/2608.07621)
  - Hsu-kuang Chiu, Stephen F. Smith
  - Publisher: Carnegie Mellon University
  - Publish Date: 2026.08.07
  - Task: End-to-End
  - Summary：
    - CMU-Drive is a closed-loop end-to-end benchmark for evaluating cooperative autonomous driving with multiple connected autonomous vehicles operating in safety-critical driving scenarios with background traffic participants.
    - V2V-VLA is a cooperative Vision-Language-Action model that integrates cooperative driving into a single forward pass by jointly generating driving actions, future waypoints, language reasoning, and communication policies.
    - Experiments establish the first benchmark and baseline for cooperative VLA driving, providing a foundation for future research on multi-agent, closed-loop, end-to-end cooperative autonomous driving.

- [Adaptive-WAM: Quality-Guided Early-Exit Planning from Intermediate Video-Diffusion Features](https://arxiv.org/abs/2608.06008)
  - Sining Ang, Yuguang Yang, Yan Wang
  - Publish Date: 2026.08.06
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Adaptive-WAM is a quality-aware multi-exit planner built on a Wan2.2-5B backbone, with trajectory diffusion heads attached to selected DiT blocks.
    - It uses a lightweight trajectory-quality scorer to terminate inference once the best decoded trajectory satisfies a quality threshold, otherwise continuing from cached hidden states to deeper exits.
    - It avoids iterative classifier-free denoising and VAE decoding for future-video synthesis, achieving 90.8 PDMS with adaptive single-trajectory planning, 92.6 PDMS with a fixed-exit variant, 89.9 EPDMS on NAVSIM v2, and transfer to nuScenes without target-domain fine-tuning.

- [muSync-GS: Physics-Synchronized Driving Video Synthesis for Weather and Geometric Road Hazards](https://arxiv.org/abs/2608.04412)
  - Yang Chen, Yicheng Zhu, Tao Li, Zilin Bian
  - Publish Date: 2026.08.05
  - Task: Generation
  - Summary：
    - muSync-GS is a physics-synchronized framework for driving video synthesis under adverse-weather and road-elevation hazards, jointly coupling road-surface condition with tire friction and road-elevation profile with axle excitation.
    - It uses a calibrated vehicle model to predict speed, slip ratio, normal loads, and pitch for constructing ego-camera trajectories and synchronized physical annotations.
    - On 12 held-out CarSim cases, it achieves mean case-wise RMSEs of 0.0273 m/s for speed, 0.0590 degrees for pitch, 0.0101 for slip ratio, and 26.61 N for per-wheel normal load, while synchronizing controllable scene edits with vehicle responses.

- [Radar4D-VLM: Proposal-Grounded Temporal 4D Radar Reasoning Across Frozen Language Models](https://arxiv.org/abs/2608.04130)
  - Jiaju Han, Xuemeng Sun, Qike Zhang, Xiang Chen, Luwei Yang, Jiahuan Long, Yiwei Wei, Jiujiang Guo, Chengyin Hu
  - Publish Date: 2026.08.04
  - Task: Reasoning
  - Datasets: [K-Radar](https://github.com/kaist-avelab/K-Radar)
  - Summary：
    - Radar4D-VLM is a radar-only temporal vision-language model that reasons from ten consecutive 4D-radar point-cloud sweeps without camera or LiDAR input.
    - It extracts geometrically grounded object proposals and organizes radar evidence into object, scene, and kinematic tokens, which are mapped into frozen language backbones with a parameter-efficient projector and auditable prediction heads.
    - On sequence-isolated K-Radar development validation, Top-64 proposal recall reaches 98.13% at 4 m, and the radar-token interface remains compatible across Qwen, Phi, Mistral, Llama, and Gemma backbones, while matched language-control runs show sensor dependence but no stable direct-head gain from aligned language supervision.

- [The Evolutionary Origin of Values: implications for AI alignment, sentience and existential risk](https://arxiv.org/abs/2608.03361)
  - Francis Heylighen
  - Publish Date: 2026.08.04
  - Summary：
    - Traces the evolutionary origin of value in biological organisms, arguing that values emerge from autopoiesis and natural selection's vicarious selectors.
    - Contrasts LLMs as allopoietic and allotelic systems that lack autonomous drives for self-preservation, dominance, resource competition, or embodied suffering.
    - Concludes that the real alignment challenge is ensuring LLMs intelligently apply learned ethical values, and that the orthogonality and instrumental convergence theses do not apply to them.

- [RealWeather: Realistic and Scene-Faithful Weather Translation with Driving World Models](https://arxiv.org/abs/2608.02953)
  - Yuwei Ning, Liangzhi Wang, Yi Xiao, Zhenhua Wu, Yun Pang, Mingkun Chang, Jichang Li, Guanbin Li
  - Publisher: Huazhong University of Science and Technology
  - Publish Date: 2026.08.03
  - Project Page: [RealWeather](https://hust-umi.github.io/RealWeather/)
  - Task: Perception
  - Summary：
    - RealWeather is a driving world model for realistic and scene-faithful weather translation, learning authentic weather dynamics directly from real-world videos.
    - It employs Progressive Realism Bootstrapping with a Pseudo-Clear Generation pipeline to bridge the pseudo-to-real domain gap and support bidirectional clear-adverse translation.
    - Scene-Fidelity RL Optimization penalizes alterations to safety-critical driving elements, improving visual realism, structural preservation, long-tail weather generation, and zero-shot out-of-distribution generalization.

- [MoRAL: Sensor-Grounded BEV Reasoning for Compact VLMs toward Edge-Oriented Autonomous Driving](https://arxiv.org/abs/2608.02449)
  - Ambarish Govindarajulu Kaliamurthi, Kaikai Liu
  - Publish Date: 2026.08.03
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - MoRAL is a two-stage fine-tuning pipeline that teaches Cosmos-Reason2-2B to read a physics-encoded BEV representation and reason over it for driving decisions.
    - It externalizes spatial perception into the input image by encoding LiDAR metric distance, object class, and radar Doppler velocity, avoiding a learned 3D backbone at inference.
    - Stage 1 trains the vision encoder on 60,000 grounding records; Stage 2 trains the full model on 57,696 chain-of-thought records, achieving gains on seven of eight nuScenes question types and improving emergency braking recall.

- [TALSC: Timeliness-Aware Large-Small VLM Collaboration for Infrastructure-Assisted Autonomous Driving](https://arxiv.org/abs/2608.01998)
  - Mengmeng Zhu, Yuxuan Sun, Wei Chen, Bo Ai
  - Publish Date: 2026.08.03
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - TALSC is a timeliness-aware large-small VLM collaboration framework for infrastructure-assisted autonomous driving, addressing on-board compute constraints and latency-induced timeliness degradation.
    - It models AoI evolution for VLM inference and derives a timeliness metric coupling AoI, token length, and task performance, then proposes an online scheduling algorithm with guaranteed performance.
    - Simulations on nuScenes show TALSC outperforms baselines, achieving up to a 12.6% normalized improvement in Micro-F1.

- [Deferred Exposure of Future Trajectories for Verifiable Reasoning in Autonomous Driving VLMs](https://arxiv.org/abs/2608.01755)
  - Zixuan Huang, Yang Zhou, Kaixuan Wang, Guli Zhang, Hongyan Xie, Yakun Zhu, Hao Geng, Xiaozhi Chen, Yikun Ban, Deqing Wang
  - Publish Date: 2026.08.03
  - Task: Reasoning
  - Summary：
    - Identifies trajectory anchoring bias in chain-of-thought annotations for autonomous driving VLAs when teacher models are exposed to logged ground-truth future trajectories, leading to less causally faithful reasoning and more hallucinations.
    - Introduces AD-MCQ, which reformulates planning as multiple-choice selection among explicit trajectory candidates, enabling verifiable trajectory-level decisions without open-ended geometric synthesis.
    - Proposes DEFT-RLVR, deferring future trajectory exposure from pre-decision anchors to post-decision verification targets, improving AD reasoning while preserving general visual capabilities.

- [STAR-VLM: Spatiotemporal Grounding Vision-Language Models for Motion and Velocity Estimation via Automotive Radar Supervision](https://arxiv.org/abs/2608.01535)
  - Pou-Chun Kung, Aryaman Rao, Utkrisht Sahai, Hemanth Murali, Yi Liu, Rui-Yu Lin, Katherine A. Skinner
  - Publish Date: 2026.08.02
  - Task: Reasoning
  - Summary：
    - STAR-VLM is an automotive radar-supervised framework that enhances spatiotemporal vision-language models with motion reasoning and metric velocity estimation for autonomous driving.
    - By leveraging radar range and Doppler measurements as label-free ground truth during training, STAR-VLM improves metric spatiotemporal reasoning without complex preprocessing or expensive human annotations.
    - Experiments demonstrate state-of-the-art performance on motion classification and metric velocity estimation, outperforming task-specific methods.

- [PRISM: Privileged Probabilistic Latent Supervision for End-to-End Autonomous Driving Motion Planning](https://arxiv.org/abs/2608.01201)
  - Volodymyr Havrylov, Faris Janjoš, Andreas Look, Jürgen Mathes, Andreas Geiger
  - Publish Date: 2026.08.02
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Investigates VLM latent supervision for end-to-end autonomous driving, finding that performance gains stem from latent connections to ground-truth data rather than VLM reasoning.
    - Proposes a probabilistic deep supervision framework that regularizes intermediate latent representations directly from GT data by treating model latents as reparameterizable distributions and optimizing via the Evidence Lower Bound.
    - On nuScenes, supervising trajectory-related latents with future GT paths reduces planning L2 error by 8% and collision rate by 3% compared with vectorized baselines, with negligible computational overhead.

- [WAM-Diff2: Hierarchical AR-to-Diffusion Distillation for Highly Efficient Autonomous Driving VLA](https://arxiv.org/abs/2608.01035)
  - Zhihao Zhu, Hanlin Shang, Mingwang Xu, Feipeng Cai, Zhuolin He, Yaoyi Li, Jianhua Han, Hang Xu, Siyu Zhu
  - Publish Date: 2026.08.02
  - Task: End-to-End
  - Summary：
    - WAM-Diff2 is a multi-task discrete diffusion VLA framework that transforms pre-trained autoregressive generalists into parallel diffusion models using a three-stage hierarchical distillation strategy.
    - It bridges mismatched causal/bidirectional attention patterns and divergent optimization objectives through progressive block-wise adaptation, block-wise distillation, and model-wise cross-scale distillation, preserving semantic foundations while accelerating inference.
    - Evaluations across driving understanding, perception, and planning benchmarks show reduced exposure bias, performance parity with autoregressive baselines, and up to 15.1x decoding acceleration with system-level optimizations including FlashInfer and CUDA Graphs.

- [WM-Cov: Test Adequacy for Interactive World-Model-Style Autonomous Driving Simulation](https://arxiv.org/abs/2608.00298)
  - Jianxun Cui, Ping Wu, Stanisa Peric, Marko Milojkovic, Vladan Devedzic
  - Publish Date: 2026.07.31
  - Task: Planning
  - Summary：
    - WM-Cov formulates interactive world-model-style testing adequacy and introduces a provider-agnostic evaluation layer that converts raw provider outputs into requested, realized, and valid evidence.
    - It reports adequacy through coverage growth, valid-failure discovery, failure-mode diversity, realism, artifact suppression, duplicate accounting, and valid-evidence precision.
    - Studies on TeraSim/SUMO events, WM-like mixed trace pools, and a DriveArena matrix show that dangerous-looking events can include valid ADS failures, duplicates, partial realizations, and artifacts, supporting evaluation by convergence of valid interactive evidence under budget.

- [Latent-Centroid Steering: Single-Pass Classifier-Free Guidance for Command-Aligned Autonomous Driving](https://arxiv.org/abs/2608.00237)
  - Meibo Hu, Jiamian Wang, Pichao Wang, Zhiqiang Tao
  - Publish Date: 2026.07.31
  - Code: [LCS](https://github.com/codingmlinprocess/LCS)
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Latent-Centroid Steering (LCS) addresses the command-following gap in VLM-based end-to-end autonomous driving, identified as conditional policy collapse.
    - Introduces a principled classifier-free guidance formulation for regression-based vision-language driving, interpreting CFG as isolating the instruction-induced residual in action space.
    - Proposes single-pass guidance using class-level latent shifts toward precomputed command-specific centroids, reducing inference latency by ~50% while improving command adherence on Bench2Drive and nuScenes.

- [LLM-Guided Transformation of Non-Critical Driving Scenes into Safety-Critical Scenarios Using Augmented Reality](https://arxiv.org/abs/2609.20318)
  - Noura Fady, Farah Khaled, Catherine M. Elias
  - Publish Date: 2026.07.31
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces an automated pipeline that transforms safe driving scenes into safety-critical scenarios by combining computer vision, Large Language Models (LLMs), and Augmented Reality (AR).
    - Detects and tracks road users, extracts safety features including distance, velocity, motion direction, and Time-to-Collision (TTC), and assesses scene criticality; an LLM generates realistic collision-inducing objects and behaviors integrated into the original scene via AR.
    - Evaluated on the nuScenes dataset, achieving 97.52% safety classification accuracy and successfully generating realistic scenarios such as pedestrian crossings, rear overtaking vehicles, and sudden-stop events.

- [Outcome-Guided Distillation: A Teacher-Student Framework to Advance VLM Reasoning in Autonomous Driving](https://arxiv.org/abs/2607.29052)
  - Zeyu Dong, Yimin Zhu, Yu Wu, Yu Sun
  - Publish Date: 2026.07.31
  - Task: End-to-End
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary：
    - Proposes a teacher-student framework that integrates structured reasoning and geometric precision for end-to-end autonomous driving with Vision-Language Models.
    - Introduces reflective reasoning in the teacher model to refine logical explanations under ground-truth action supervision, and distills reasoning into a student model via supervised fine-tuning.
    - Designs a separate waypoint decoder to convert textual reasoning into continuous trajectories, improving zero-shot reasoning, waypoint accuracy, and inference efficiency on Waymo benchmarks.

- [Auto-JEPA: A Latent World Model of Continuous Intent for End-to-End Autonomous Driving](https://arxiv.org/abs/2607.29031)
  - Jiwei Yang, Zhengxian Chen, Chaosheng Huang, Jun Li
  - Publish Date: 2026.07.31
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Auto-JEPA is an action-oriented latent world model that learns continuous future driving intent through joint-embedding prediction, avoiding dense future-world reconstruction.
    - It predicts an intent embedding aligned with the latent representation of the future ego trajectory, retrieves executable trajectories from a fixed trajectory memory, and ranks them with a scene-conditioned candidate selection module.
    - It achieves 91.3 PDMS on NAVSIM v1 and 89.1 EPDMS on NAVSIM v2, and semantic occlusion experiments show it focuses on planning-relevant dynamic-agent regions.

- [Mitigating Compounding Error via Video Representation Regularization](https://arxiv.org/abs/2607.27036)
  - Taiye Chen, Qi Zhang, Yisen Wang
  - Publish Date: 2026.07.29
  - Task: Prediction
  - Datasets: [VBench](https://github.com/Vchitect/VBench)
  - Summary：
    - Investigates the internal representation dynamics of video diffusion-based world models and finds that compounding error in sliding-window autoregressive inference is tightly coupled with dimensional collapse of hidden representations, with effective rank dropping sharply at the onset of generation drift.
    - Shows that pure training data scaling fails to improve resistance to error drift, contradicting mainstream scaling paradigms, and adopts erank as a quantitative metric for error accumulation.
    - Proposes video representation regularization, a lightweight training constraint that stabilizes latent representations and suppresses iterative error accumulation, improving VBench Aesthetic Quality from 38.65 to 55.56 and Imaging Quality from 44.37 to 72.08 over Diffusion Forcing.

- [Reasoning to Regulate: Chain-of-Thought for Traffic Rule Understanding](https://arxiv.org/abs/2607.24199)
  - Yueru Luo, Xu Yan, Changqing Zhou, Yiming Yang, Chao Zhan, Shuqi Mei, Chao Zheng, Zhen Li
  - Publish Date: 2026.07.27
  - Task: Reasoning
  - Summary：
    - Proposes a reasoning-based framework that equips vision-language models with chain-of-thought capabilities for traffic regulation understanding and regulation-aware autonomous driving.
    - Introduces a scalable CoT curation pipeline that bootstraps rationales from a strong LLM via a two-round strategy and uses a VLM-based verifier to filter incorrect cases, producing high-quality (CoT, answer) pairs.
    - Adopts a two-stage training scheme with supervised fine-tuning followed by GRPO reinforcement learning using answer-grounded, fine-grained rewards; experiments on MapDR demonstrate improved interpretability and accuracy.

- [HyWorldVLA: A Vision-Language-Action Model with Hybrid World Modeling for Autonomous Driving](https://arxiv.org/abs/2607.20988)
  - Quanfu Yu, Xian Wu, Hao Xu, Liulong Ma
  - Publish Date: 2026.07.23
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - HyWorldVLA is a hybrid world-VLA framework that unifies pixel-level supervision and latent representation learning for end-to-end autonomous driving.
    - It pre-trains by predicting video latents encoded by a pre-trained video VAE while reconstructing video frames for pixel-level grounding, then co-fine-tunes to predict latent features fed into an action expert for trajectory generation.
    - Experiments on NAVSIM v1 and v2 show significant improvements over pixel-based and latent-based world model baselines, and present the first comprehensive qualitative and quantitative analysis of world model noise robustness.

- [PerceptDrive: Perception Prior World-Action Modeling with Adaptive Expert Routing for End-to-End Autonomous Driving](https://arxiv.org/abs/2607.20175)
  - Yushan Liu, Tianxiong Lv, Bohua Wang, Hangqi Fan, Chenxu Zhao, He Zheng, Xuchang Zhong, Yifan Xie, Congyang Zhao, Zhihao Liao, Leigang Luo, Yang Cai, Xiao-Ping Zhang, Wenbo Ding
  - Publish Date: 2026.07.22
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - PerceptDrive is a perception prior world-action modeling framework with adaptive expert routing, addressing the prior-to-plan transfer problem for end-to-end autonomous driving.
    - It feeds teacher-distilled priors from a frozen driving-adapted provider and dense observation latents from a frozen self-supervised video encoder into a trainable expert-routed world-action model with expert-specific query branches, prior-retention objectives, and scene-conditioned soft-gate routing.
    - PerceptDrive achieves state-of-the-art performance with 90.4 PDMS on NAVSIM v1 and 90.2 EPDMS on NAVSIM v2, generating one trajectory per planning step with a single front-facing camera and no test-time scoring, reranking, or search.

- [SafeGen: Goal-Conditioned Video Diffusion of Safety-Critical Scenarios for VLM-Based Autonomous Driving](https://arxiv.org/abs/2607.19701)
  - Jiangfan Liu, Zexuan Cui, Tianyuan Zhang, Zonglei Jing, Zonghao Ying, Yaoyuan Zhang, Jiakai Wang, Xiaoqi Jiang, Aishan Liu, Xianglong Liu
  - Publish Date: 2026.07.22
  - Task: End-to-End
  - Summary：
    - SafeGen is a goal-conditioned diffusion framework for safety-critical scenario generation in VLM-based autonomous driving, addressing the sim-to-real gap and the lack of realistic human-vehicle interaction dynamics in simulator-based pipelines.
    - It formulates scenario generation as a goal-conditioned diffusion process where a predefined catastrophic end-state serves as a strong supervisory signal, guiding temporally coherent video trajectories toward safety-critical outcomes.
    - It introduces Context Grounded End State Reasoning and End State Conditioned Video Evolution with depth-aware geometric projection and boundary-conditioned diffusion; experiments across 3 VLMADs show a 24.25% average increase in Judge Overall Score and 15.9% average improvement in real-world driving after fine-tuning.

- [Cognitive Dual-Process Planning for Autonomous Driving with Structured Scene Knowledge and Verifiable Reasoning-Action Consistency](https://arxiv.org/abs/2607.19194)
  - Zhongyao Yang, Haoyu Li, Yu Yan, Zhuangxuan Yu, Jiangfeng Nan, Jinrui Nan
  - Publish Date: 2026.07.21
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - A cognitive dual-process planning framework represents planning-relevant scene knowledge in a machine-parsable structured chain-of-thought (S-CoT) schema, with an automated data engine that integrates perception foundation models, critical-path filtering, and an expert VLM to generate S-CoT supervision without manual annotation of individual rationales.
    - A lightweight visual Arbiter estimates scene complexity before language decoding and routes each input to either fast meta-action prediction or slow structured reasoning, while a deterministic rule-based validator verifies S-CoT consistency with the final meta-action and provides rewards for Group Relative Policy Optimization (GRPO).
    - Achieves 91.8% CoT accuracy and 98.5% Logical Consistency Score in a 195-scene audit, and 80.14% planning accuracy with 97.20% LCS on 574 manually verified NAVSIM test samples while reducing average latency by 17.39% relative to applying slow reasoning to every scene.

- [GeoWorldAD: Geometry World Action Model for Autonomous Driving](https://arxiv.org/abs/2607.17521)
  - Songyan Zhang, Jinyuan Tian, Hanbing Li, Daqi Liu, Hao Chen, Wenhui Huang, Fang Li, Guang Chen, Hangjun Ye, Long Chen, Kuiyuan Yang, Chen Lv
  - Publish Date: 2026.07.20
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - GeoWorldAD, a geometry world action model that grounds trajectory planning in ego-aligned 3D space and anticipates short-horizon scene evolution with latent future geometry tokens.
    - It progressively aggregates multi-scale present geometry and latent future geometry through iterative trajectory refinement.
    - Experiments on NAVSIM v1 and v2 demonstrate state-of-the-art performance, highlighting the effectiveness of explicit 3D geometry grounding and future geometry world modeling for safe and efficient autonomous driving.

- [WorkDrive: Roadwork Chain of Causation for Autonomous Driving](https://arxiv.org/abs/2607.14727)
  - Tianyi Jiang, Wen Zhang, Sihan Yang, Ming Lu, Wentao Zhang
  - Publish Date: 2026.07.16
  - Task: Planning
  - Datasets: ROADWork
  - Summary：
    - WorkDrive constructs perception-grounded causal reasoning for roadwork zones by extracting structured scene facts and injecting them into a Chain-of-Causation annotation pipeline.
    - It uses supervised fine-tuning on reasoning labels followed by reinforcement learning with consistency between lateral meta-actions and the predicted trajectory as the sole reward.
    - On ROADWork, the roadwork CoC reduces trajectory average displacement error (ADE) by 9.0%, and consistency-based GRPO yields a further 3.0%, achieving progressive improvement over the trajectory-only baseline.

- [Chat2Scenic: An Iterative RAG-Based Framework for Scenario Generation in Autonomous Driving](https://arxiv.org/abs/2607.14387)
  - Yuan Gao, Wenting Miao, Mattia Piccinini, Haoyu Wang, Qunying Song, Johannes Betz
  - Publisher: Technical University of Munich
  - Publish Date: 2026.07.15
  - Code: [Chat2Scenic](https://github.com/TUM-AVS/chat2scenic)
  - Task: Planning
  - Summary：
    - Chat2Scenic is the first iterative retrieval-augmented framework to generate scenario scripts in Domain Specific Language (DSL) for autonomous driving.
    - It provides a chatbot interface for interactive scenario refinement and integrates Retrieval-augmented Generation (RAG) to ground scenario generation in regulatory knowledge and DSL syntax.
    - It introduces an open benchmark of 123 scenarios from NHTSA and United Nations Vehicle Regulations, achieving 76.42% CSR and 58.17% FA, outperforming existing methods.

- [M4World: A Multi-view Multimodal Driving World Model for Interactive Object Manipulation and Minute-long Streaming](https://arxiv.org/abs/2607.14005)
  - Ke Cheng, Hanqiao Ye, Lei Shi, Yahui Liu, Yunhan Shen, Jingtao Dong, Zhenke Wang, Wenxuan Ao, Weixiang Xu, Kaining Huang, Shuhan Shen
  - Publish Date: 2026.07.15
  - Task: Prediction
  - Summary：
    - M4World is a multi-view multimodal driving world model that synthesizes future surround-view video and synchronized LiDAR scans while supporting interactive object manipulation and stable minute-long streaming.
    - It achieves fine-grained object manipulation through a flexible conditioning interface and stable minute-long streaming via a multi-stage training framework with online causal generation in only four denoising steps.
    - It introduces an automated VLM-based judging pipeline for controllability evaluation and demonstrates potential for controllable, scalable driving simulation.

- [S-squared-VLA: Decoupling Semantic and Spatial Streams in Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2607.13926)
  - Jianguo Yu, Rukang Wang, Duanfeng Chu, Chen Wang, Renju Feng, Liping Lu
  - Publish Date: 2026.07.15
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - S-squared-VLA explicitly decouples the semantic and spatial streams in Vision-Language-Action models, using hierarchical bridging for multi-scale VLM intent reasoning while an independent spatial stream bypasses the autoregressive language bottleneck to preserve uncompressed spatial features.
    - A dual-stream planning adapter fuses high-level semantic intent with precise spatial constraints via cascaded attention mechanisms, and auxiliary perception supervision equips the model with rich spatial and geometric priors.
    - On the NAVSIM closed-loop benchmark, it achieves a PDMS of 87.1, a new state-of-the-art for VLA models under purely supervised fine-tuning, with the highest No Collision rate of 98.4 among all evaluated methods.

- [Ego-Dynamics-Augmented World Model for Autonomous Driving with Zero-Shot Cross-Embodiment Adaptation](https://arxiv.org/abs/2607.13410)
  - Zhidong Wang, Jingsong Liang, Zirui Li, Zhan Chen, Han Yu, Chen Lv
  - Publish Date: 2026.07.15
  - Task: End-to-End
  - Summary：
    - DynaDreamer introduces an ego-dynamics-augmented world model that conditions latent distributions on a physics-informed ego-dynamics context from a lateral dynamics model with a neural tire force formulation.
    - A neural-ODE encoder-decoder extracts this context online and identifies chassis parameters, removing ego-motion terms from transition entropy and prior-posterior KL divergence.
    - The framework enables zero-shot cross-embodiment adaptation without per-platform retraining, achieving 28% and 43% improvements in urban and highway success rates and up to 73% gain over the base Transformer WM on unseen chassis.

- [Technical Report on the CVPR 2026@AdvML Workshop Challenge](https://arxiv.org/abs/2607.11560)
  - Tianyuan Zhang, Zonglei Jing, Jiangfan Liu, Ligong Zhang, Ke Ma, Chengzhi Sun, Xiaohai Xu, Zhirui Zhang, Qianqian Xu, Qingming Huang, Hanyu Fang, Junhua Liu, Zheng Wang, Xiaoliang Liu, Yuanbo Li, Shuai Gui, Bin Wang, Menghe Zheng, Jing Nie, Hanyang Meng, Zeyang Zhang, Xiang Zhang, Yongxuan Zhu, Rui Ding, Hainan Li, Yongkang Zhang, Zhilei Zhu, Xianglong Kong, Jin Hu, Zonghao Ying, Yisong Xiao, Lei Chen, Haotong Qin, Jiakai Wang, Aishan Liu, Ruikai Li, Julia Karbing, Yinpeng Dong, Zhenfei Yin, Shao Jing, Xia Hu, Jingyi Xu, Juntao Dai, Xinyun Chen, Vishal M. Patel, Xianglong Liu, Dawn Song, Alan Yuille, Philip H. S. Torr, Dacheng Tao
  - Publish Date: 2026.07.13
  - Task: VQA
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary：
    - This report presents the CVPR 2026@AdvML Workshop Challenge on adversarial multimodal attacks against autonomous-driving Vision-Language Agents (VLAs).
    - The challenge is built on DriveLM-style multi-view VQA with six synchronized camera images and structured question-answer pairs, requiring adversarial images and suffix-only textual perturbations that preserve image fidelity and limit textual cost.
    - It comprises two phases, with Phase II adding a hidden black-box model for transferability, and analyzes five leading submissions to identify recurring attack patterns and vulnerabilities in driving VLAs.

- [LIDAR-AD: A Decoder-Free Latent-Interaction Dreamer with Action-Residual Chains for Autonomous Driving](https://arxiv.org/abs/2607.11964)
  - Yongzhi Liu, Yang Xiao, Zhong Cao, Zeng Kang, Sunan Zhang, Zhaozhi Dong, Guojun Yu, Weichao Zhuang
  - Publish Date: 2026.07.12
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuplan.org/)
  - Summary：
    - LIDAR-AD is a decoder-free Latent-Interaction Dreamer with Action-Residual Chains for autonomous driving.
    - It replaces observation reconstruction with redundancy-reduced latent alignment and models vehicle control as residual action updates using residual-action sequence contrastive learning.
    - Experiments across simulated driving scenarios and nuPlan-derived log-reconstructed scenarios show consistent improvements over world-model baselines and strong transferability.

- [Large Language Model Enhanced Differentiable Trajectory Planning for IoT-Enabled Autonomous Driving](https://arxiv.org/abs/2607.10438)
  - Shihao Zhang, Jing Yang, Ziyu Song, Zheng Lin, Sunil Prajapat, Zhaochen Xia, Hemant Ghayvat, Haitao Ding, Lip Yee Por, Ashok Kumar Das
  - Publish Date: 2026.07.11
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuplan.org/)
  - Summary：
    - Proposes an LLM-enhanced differentiable trajectory planning framework for IoT-enabled autonomous driving, addressing imitation learning limitations in long-tail interactions, constrained refinement, and real-time semantic utilization.
    - Introduces surrounding-agent-centric data augmentation and a complexity-aware asynchronous LLM-based semantic enhancement module to improve training distribution and extract high-level scene semantics with controlled overhead.
    - Incorporates differentiable optimization with explicit residual penalties and gradient backpropagation to the upstream planner, achieving top nuPlan Hard20 scores and verifying CARLA-ROS deployment.

- [WCog-VLA: A Dual-Level World-Cognitive Vision-Language-Action Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2607.08375)
  - Xuerun Yan, Zhexi Lian, Nuoheng Zhang, Shiyu Fang, Haoran Wang, Chen Lv, Jia Hu, Binyang Song
  - Publish Date: 2026.07.09
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - WCog-VLA is a novel dual-level World-Cognitive Vision-Language-Action framework that bridges semantic world forecasting with generative world evolution to enable proactive autonomous driving.
    - At the semantic level, it unifies world cognition and reasoning by incorporating 3D spatial perception, injecting agent tokens to capture world dynamics, and enabling Game-theoretic Chain-of-Thought reasoning.
    - At the generative level, it introduces the Aligned Decoupled Diffusion Transformer (ADDT) for physically-plausible joint multi-agent trajectory synthesis, reduces denoising steps via scene representation alignment, constructs an 85k Game-CoT dataset, and achieves a SOTA PDMS score of 92.9 on NAVSIM.

- [CARLA-GS: Decoupling Representation, Reasoning, and Physics Simulation for Autonomous Driving Corner-Case Synthesis](https://arxiv.org/abs/2607.07601)
  - Kaicong Huang, Meng Ma, Ruimin Ke
  - Publish Date: 2026.07.08
  - Task: Planning
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/)
  - Summary：
    - CARLA-GS is a modular corner-case synthesis pipeline that decouples visual representation, semantic reasoning, and physics-based execution while maintaining tight cross-module coupling.
    - It reconstructs an editable Gaussian scene from real driving data with geometry-consistent constraints, uses a multi-agent LLM for scene-level reasoning and intent-level waypoint generation, and delegates low-level motion control to CARLA with a PID controller for kinematic and dynamic feasibility.
    - Experiments on the Waymo Open Dataset show controllable corner-case generation and photorealistic, spatiotemporally consistent videos aligned with semantic intent and physically feasible motion.

- [Validate the Dream Before You Trust Its Verdict: Admissibility for World-Model Simulators](https://arxiv.org/abs/2607.07196)
  - Christian Oefinger, Finn Rasmus Schäfer, Korbinian Moller, Mattia Piccinini, Johannes Betz
  - Publish Date: 2026.07.08
  - Task: Planning
  - Summary：
    - Proposes an admissibility ladder (L0-L4) that a World-Model simulator must climb before its closed-loop verdicts are accepted as assurance evidence.
    - Builds on safety-critical simulation practices including Verification, Validation & Accreditation (VV&A), Safety of the Intended Functionality (SOTIF), and scenario-based testing standards, with an embodiment-agnostic framework instantiated in autonomous driving.
    - Demonstrates on two driving World Models that higher visual generation quality (L0) does not predict action-following robustness (L1-L2), revealing a reversal and questioning visual fidelity as a trust proxy.

- [A knowledge-augmented dataset of high-risk driving scenarios with LLM annotations for autonomous driving](https://arxiv.org/abs/2607.07103)
  - Heye Huang, Jingguang Li, Zhiyuan Zhou, Paul Liang, Mingyu Wu, Kitae Jang, Jianqiang Wang
  - Publish Date: 2026.07.08
  - Task: Reasoning
  - Summary：
    - K-Risk is a knowledge-augmented dataset that combines structured driving trajectories with LLM-generated semantic annotations for safety-critical driving scenarios.
    - It integrates 20 human-driven and autonomous-vehicle trajectory datasets from Europe, China, and the United States, covering highways, urban freeways, intersections, and roundabouts.
    - Using a unified risk-centric extraction pipeline, K-Risk curates 31,398 high-risk events and a 1,036-event extreme near-collision subset, with synchronized trajectory, metadata, and language triplet annotations including structured scenario descriptions, abnormal-behavior notifications, and validated causal risk analyses and action recommendations.

- [Flow-ERD: Agent-type Aware Flow Matching with Entropy-Regularized Distillation for Diverse Traffic Simulation](https://arxiv.org/abs/2607.06957)
  - Seulbin Hwang, Kiyoung Om, Daejung Kim, Jinhan Lee
  - Publish Date: 2026.07.08
  - Project Page: [Flow-ERD](https://seulbinhwang.github.io/flow-erd-project-page/)
  - Task: Prediction
  - Datasets: [WOSAC](https://waymo.com/open/challenges/2025/sim-agents/)
  - Summary：
    - Flow-ERD, a multi-agent traffic simulator that pursues realism and diversity jointly, built on an Agent-Type Aware Flow Matching (AFM) backbone that couples flow matching's multi-modal expressiveness with type-specific kinematic execution.
    - A second stage, Entropy-Regularized Distillation (ERD), fine-tunes the closed-loop rollout distribution with an entropy-regularized reverse-KL objective, mitigating covariate shift while explicitly preventing collapse onto high-density modes.
    - Flow-ERD ranks first on the WOSAC test benchmark and dominates the realism–diversity Pareto front among reproducible baselines, evaluated with a log-free diversity metric alongside standard realism scores.

- [VLM-CASE: Vision-Language Model Enabled Context-Adaptive Safety Envelopes for Anticipatory Safe Autonomous Driving](https://arxiv.org/abs/2607.05180)
  - Tianjia Yang, Ke Li, Ruwen Qin, Xianbiao Hu
  - Publish Date: 2026.07.06
  - Code: [VLM-CASE](https://github.com/ytj254/VLM-CASE)
  - Task: Planning
  - Summary：
    - VLM-CASE is a framework that gives autonomous vehicles anticipatory capacity, using a LoRA fine-tuned vision-language model to reason about road surface and visibility conditions from front-camera images while motion stays bounded by a formal safety model.
    - The VLM output parametrizes a context-adaptive safety envelope (CASE) derived from physical limits and responsibility-sensitive safety guarantees, coupling braking and steering through a shared friction budget, with a model predictive controller driving freely within the envelope while the VLM runs asynchronously.
    - Closed-loop CARLA validation across weather, road-surface, and lighting conditions shows VLM-CASE-MPC completes all trials, outperforming a conventional MPC baseline and a state-of-the-art VLM-integrated controller, with ablations confirming that friction and visibility adaptations are complementary.

- [Do Vision-Language-Action Models Mean What They Say? On the Role of Faithfulness in Embodied Reasoning](https://arxiv.org/abs/2607.04681)
  - Matthew Foutter, Matteo Cercola, Lena Wild, Yunshan Wang, Michelle Li, Daniele Gammelli, Marco Pavone
  - Publish Date: 2026.07.06
  - Project Page: [Pinocchio](https://mjf-su.github.io/pinocchio/)
  - Task: Reasoning
  - Summary：
    - Distinguishes functional reasoning, where reasoning improves task performance, from faithful reasoning, where reasoning reflects the policy's internal decision process, and argues that SoTA alignment is necessary but insufficient for faithfulness.
    - Uses human evaluation of a SoTA autonomous driving reasoning model to show inconsistent coupling between reasoning quality and downstream trajectory improvement.
    - Introduces Pinocchio, a learned critic scoring observation grounding and stepwise coherence, as a dense reward for RL post-training; it improves faithfulness by 4% and 18% over SoTA alignment and trajectory-error baselines, and improves responsiveness to rare counterfactual scenarios by 1.6x.

- [PixelPilot: Scalable Vision-Language-Action Models for End-to-End Autonomous Driving](https://arxiv.org/abs/2607.04637)
  - Pin Tang, Guoqing Wang, Xiangxuan Ren, Zhongdao Wang, Guodongfang Zhao, Bailan, Chao Ma
  - Publish Date: 2026.07.06
  - Task: Planning
  - Summary：
    - PixelPilot is a novel Vision-Language-Action (VLA) model for end-to-end autonomous driving that features a decoupled planning and lifting paradigm.
    - It reformulates scene understanding and trajectory prediction as sensor-agnostic 2D-to-2D tasks in the image plane for scalable training across diverse datasets, and deterministically lifts planned 2D trajectories to 3D during inference.
    - A knowledge-instilled policy learning strategy applies dense intermediate rewards via Group Relative Policy Optimization (GRPO) to enforce a rigorous causal chain from visual perception to spatial planning, achieving state-of-the-art open-loop and closed-loop performance.

- [RoboVista: Evaluating Vision Language Models for Diverse Robot Applications](https://arxiv.org/abs/2607.04610)
  - Shuangyu Xie, Kaiyuan Chen, Ziyang Chen, Simeon Adebola, Yixuan Huang, Zehan Ma, Tianshuang Qiu, Wentao Yuan, Dhruv Shah, Pannag R. Sanketi, Ken Goldberg
  - Publish Date: 2026.07.06
  - Task: VQA
  - Summary：
    - Proposes Robot Question Answering (RQA), a modular evaluation framework, and RoboVista, a benchmark curated from real robotic systems, research papers, and expert annotations.
    - RoboVista contains 474 VQA instances with human-annotated reasoning and covers 39 unique task types across agricultural, industrial, domestic, surgical robotics, autonomous driving, and open robot datasets.
    - Experiments show that state-of-the-art VLMs exhibit substantial gaps, and physical robot experiments suggest a strong correlation between RoboVista performance and real-world task execution.

- [CRISP: A Spatiotemporal Camera-Radar Backbone for Driving via Forecasting-Based World-Model Pretraining](https://arxiv.org/abs/2607.04541)
  - Jingyu Song, Yi Liu, Katherine A. Skinner
  - Publish Date: 2026.07.05
  - Project Page: [CRISP](https://umfieldrobotics.github.io/CRISP)
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - CRISP is a spatiotemporal camera-radar backbone pretrained through forecasting-based representation learning, predicting future LiDAR point clouds as privileged supervision while requiring only camera and radar at deployment.
    - It introduces an enhanced radar encoder, radar-enhanced temporal self-attention, and multimodal feature rendering with modality innovation gating to inject radar range and Doppler cues into BEV temporal propagation.
    - Experiments on nuScenes show improved long-horizon point cloud forecasting and effective transfer to downstream tasks including 3D detection, tracking, online mapping, motion forecasting, future occupancy prediction, and planning.

- [CritiqueDriveVLM: From Verifier-Guided Reinforcement Learning to Latent Thought Distillation for Autonomous Driving](https://arxiv.org/abs/2607.04179)
  - Zhaohong Liu, Hao Ye, Xianlin Zhang, Mengshi Qi
  - Publisher: Beijing University of Posts and Telecommunications
  - Publish Date: 2026.07.05
  - Code: [CritiqueDriveVLM](https://github.com/MICLAB-BUPT/CritiqueDriveVLM)
  - Task: Reasoning
  - Summary：
    - CritiqueDriveVLM is a unified three-stage framework that internalizes reasoning directly into a VLM to resolve the reliability-efficiency trade-off in autonomous driving.
    - It introduces Critique-Driven Multi-Turn Reinforcement Learning guided by a multi-dimensional verifier, training a robust System-2 Teacher without fragile external tools.
    - Latent Thought Distillation compresses the Teacher's reasoning into a fast, CoT-free System-1 Student, achieving 76.54% MCQ on DriveLMM-01 and reducing inference latency by 88% (to 416 ms).

- [AnchorVLA: Bridging Discrete Decisions and Continuous Trajectories for Vision-Language-Action Planning](https://arxiv.org/abs/2607.03182)
  - Qi Liu, Yabei Li, Hongsong Wang, Heng Zhang, Lei He
  - Publish Date: 2026.07.03
  - Task: Planning
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - AnchorVLA is a hierarchical decision-anchored VLA planning framework that uses trajectory-pattern anchors as an explicit interface between high-level VLA reasoning and continuous trajectory execution.
    - It introduces Decision-as-Anchor Representation, where anchor tokens encode behavior-level driving decisions as entire local motion patterns, and Decision-Anchored Residual Flow, which generates fine-grained continuous trajectories in the selected anchor-defined residual space.
    - Experiments on the Bench2Drive closed-loop benchmark show state-of-the-art Success Rate of 77.28 and a competitive Driving Score of 89.92.

- [CLEAR: Closed-Loop Reinforcement Learning at Scale for End-to-End Autonomous Driving](https://arxiv.org/abs/2607.02841)
  - Yunxiao Shi, Hong Cai, Mohammad Ghavamzadeh, Fatih Porikli
  - Publish Date: 2026.07.03
  - Task: Planning
  - Datasets: [CARLA longest6 v2](https://carla.org/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - CLEAR is a system for closed-loop reinforcement learning at scale in end-to-end autonomous driving, addressing the distribution shift between open-loop training and closed-loop inference.
    - It learns a residual waypoint policy around the waypoint prior from pretrained VLA policies and uses a heterogeneous pipeline to increase parallel simulation environments while maintaining training stability.
    - With a simple reward, CLEAR significantly outperforms previous methods and sets new state-of-the-art performance on CARLA longest6 v2 and Bench2Drive.

- [LLM-Empowered Multimodal Fusion Framework for Autonomous Driving: Semantic Enhancement and Channel-Adaptive Design](https://arxiv.org/abs/2607.01772)
  - Wen Wang, Yaping Sun, Yejun He, Hao Chen, Zhiyong Chen, Xiaodong Xu, Nan Ma, Shuguang Cui
  - Publish Date: 2026.07.02
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/), [VIRAT](https://viratdata.org/)
  - Summary：
    - LM-SCIP, a Large Language Model-centric Semantic-layer Channel-aware Integrated Perception framework, re-frames vision-radar fusion as channel-aware semantic reasoning with an LLM as a central reasoning core.
    - It couples a hierarchical radar-vision encoder with a Channel-Adaptive Semantic Module (CASM) that maps link indicators into a "Channel Prompt" to dynamically gate external radar features, and uses a LoRA-tuned LLM with a heterogeneous Mixture-of-Experts (H-MoE) to arbitrate between local visual cues and channel-conditioned radar context.
    - A decoupled multi-task decoder outputs localization, trajectory forecasting, and image reconstruction; experiments on nuScenes and VIRAT show 40.0% localization RMSE reduction versus a vision-only baseline on nuScenes and 0.214m RMSE / 0.179m minFDE (k=1) on VIRAT.

- [Teaching Vision-Language-Action Models What to See and Where to Look](https://arxiv.org/abs/2607.01658)
  - Yuguang Yang, Canyu Chen, Zhewen Tan, Yizhi Wang, Zichao Feng, Chunyang Liu, Kehua Sheng, Juan Zhang, Linlin Yang, Baochang Zhang, Yan Wang, Bo Zhang, Xianbin Cao
  - Publish Date: 2026.07.02
  - Code: [DriveTeach-VLA](https://github.com/ShivaTeam/DriveTeach-VLA)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - DriveTeach-VLA explicitly teaches VLA models what to see and where to look for end-to-end autonomous driving.
    - Driving-aware Vision Distillation (DVD) injects driving-specific perceptual priors into the vision encoder, while 2D Trajectory-Guided Prompts (2D-TGP) provide spatial conditioning aligned with feasible driving trajectories.
    - The framework achieves state-of-the-art performance on NAVSIM and nuScenes, with code available at https://github.com/ShivaTeam/DriveTeach-VLA.

- [What's Hidden Matters: Identifying Planning-Critical Occluded Agents using Vision-Language Models](https://arxiv.org/abs/2607.00283)
  - Amirhosein Chahe, Tyler Naes, Jovin D'sa, Faizan M. Tariq, Sangjae Bae, Lifeng Zhou, David Isele
  - Publish Date: 2026.07.01
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces a framework using Planning KL-divergence (PKL) to identify and rank occluded agents based on their impact on the ego vehicle's plan.
    - Uses an expert VLM (GPT-5) to generate structured annotations on nuScenes, creating a new benchmark focused on high-impact occluded-agent scenarios.
    - Demonstrates that fine-tuning VLMs on PKL-guided data yields dramatic performance improvements, with smaller fine-tuned models outperforming larger zero-shot counterparts, and PKL-guided data selection improving performance by approximately 30% over random sampling.

- [ForgeDrive: Bidirectional Cross-Conditioning for Unified Visual-Action Generation in Autonomous Driving](https://arxiv.org/abs/2606.31226)
  - Xuchang Zhong, He Zheng, Chenxu Zhao, Tianxiong Lv, Hangqi Fan, Bohua Wang, Yushan Liu, Li Gao, Zhihao Liao, Leigang Luo, Congyang Zhao, Yang Cai
  - Publish Date: 2026.06.30
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ForgeDrive is a unified autoregressive diffusion framework with visual-action cross-conditioning for autonomous driving, using an act-then-imagine paradigm to prevent errors from visual generation cascading into action planning.
    - It factorizes the future as per-timestep frame-action pairs, decouples diffusion timesteps across modalities, and uses a UniDiffuser-style noise scheduler to infer either modality from its counterpart.
    - Experiments on NAVSIM show that ForgeDrive unifies driving simulation, planning, and visual odometry in a single model, outperforming strong planners without post-training strategies.

- [Long-term Traffic Simulation via Structured Autoregressive Modeling](https://arxiv.org/abs/2606.31209)
  - Lingyu Xiao, Zexin Feng, Xintao Yan
  - Publish Date: 2026.06.30
  - Task: Prediction
  - Datasets: [Waymo Open Sim Agent Challenge (WOSAC)](https://waymo.com/open/challenges/)
  - Summary：
    - Proposes RosettaSim, a unified framework that projects scene topology, agent states, and spawning intents into a structured autoregressive stream with variable length, leveraging attention transferability and motion-language distributional consistency for stable long-horizon traffic simulation.
    - Introduces Retrieval-based Traffic Evaluation (RTE), which retrieves semantically similar real-world scenarios as context-aware reference anchors for evaluating extended rollouts.
    - Demonstrates state-of-the-art short- and long-term simulation performance on the Waymo Open Sim Agent Challenge (WOSAC), with RTE showing stronger correlation with standard metrics (r=0.83 vs. 0.74).

- [Reasoning-aware Speculative Decoding for Efficient Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2606.31160)
  - Anh Dung Dinh, Simon Khan, Flora Salim
  - Publish Date: 2026.06.30
  - Task: Planning
  - Summary：
    - Modern Vision-Language-Action planners for autonomous driving emit a chain-of-causation reasoning step before producing a trajectory, and this autoregressive reasoning dominates inference latency while the trajectory head is parallel and cheap.
    - The paper splits reasoning into two specialized paths: a routine reasoner that attends to trajectory history for predictable continuations, and a deliberative reasoner that attends to current visual evidence for novel cases, using speculative decoding as the cooperation template.
    - It introduces FlatRoPE to redirect draft attention away from visual tokens and onto trajectory-history tokens, plus Action-aware RL with an action-quality reward and static-reference KL anchor, reducing reasoning-step running time by approximately 4× relative to the Alpamayo planner.

- [Scenario Generation for Testing of Autonomous Driving Systems Using Real-World Failure Records](https://arxiv.org/abs/2606.31131)
  - Anjali Parashar, Chuchu Fan
  - Publish Date: 2026.06.30
  - Code: [crash2scenario](https://github.com/anjaliParashar/crash2scenario)
  - Task: Navigation
  - Datasets: [NHTSA ADS crash records](https://www.nhtsa.gov/automated-vehicle-safety), [MetaDrive](https://github.com/metadriverse/metadrive)
  - Summary：
    - Proposes a scenario generation pipeline that uses categorical and contextual information from historical ADS failure records in natural language format.
    - Employs modular LLM-based synthetic scenario generation compatible with a given system's testing constraints.
    - Generates diverse scenarios for autonomous navigation testing on the MetaDrive simulator using NHTSA ADS crash records, covering 4 road types, 3 non-ego vehicle movement types, and on-road anomalies such as working zones, and reveals failures within a 20-scenario testing budget.

- [OWMDrive: Causality-Aware End-to-End Autonomous Driving via 4D Occupancy World Model](https://arxiv.org/abs/2606.30421)
  - Junjie Cheng, Ruiqi Song, Ye Wu, Nanxing Zeng, Ximiao Li, Yunfeng Ai
  - Publish Date: 2026.06.29
  - Task: End-to-End
  - Summary：
    - OWMDrive is a generative end-to-end driving framework built upon an Occupancy World Model for multi-step 3D occupancy forecasting, serving as a conditional prior to guide diffusion-based planning.
    - Conditioned on current observations and predicted future states, the planner iteratively refines trajectory candidates to generate a reinforced driving trajectory.
    - By explicitly modeling scene evolution over future horizons, OWMDrive captures key spatiotemporal causal dependencies, leading to more foresighted and robust trajectory generation with improved planning reliability and safety.

- [LWDrive: Layer-Wise World-Model-Guided Vision-Language Model Planning for Autonomous Driving](https://arxiv.org/abs/2606.29879)
  - Chen Yang, Yuhao Wei, Ze Xu, Ziheng Zou, Shuang Liang, Delin Ouyang, Lingfeng Qi, Jie Li, Guofa Li
  - Publish Date: 2026.06.29
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [NAVSIM-v2](https://github.com/autonomousvision/navsim)
  - Summary：
    - LWDrive is a VLM planning framework that refines coarse trajectories through layer-wise world-model guidance, using the VLM output as an intent-aware coarse plan and progressively refining candidates with a Foresight Cascade Planner (FCP).
    - It introduces future-frame generation supervision to inject planning-relevant predictive dynamics into VLM hidden states, and FCP exploits multi-layer VLM features with historical temporal states, Action-Query representations, and multi-view BEV features for coarse-to-fine refinement.
    - A score head selects the best refined trajectory as the final planning output, achieving 92.0 on NAVSIM and 89.6 on NAVSIM-v2.

- [L2D2-GS: Learning to Densify for Feedforward Dynamic Gaussian Scene Reconstruction](https://arxiv.org/abs/2606.29374)
  - Zetian Song, Chenming Wu, Junnan Liu, Chitian Sun, Liangliang He, Hangjun Ye, Jiaqi Zhang, Siwei Ma, Wen Gao
  - Publish Date: 2026.06.28
  - Task: Perception
  - Datasets: [PandaSet](https://pandaset.org/), [Waymo](https://waymo.com/open/)
  - Summary：
    - L2D2-GS is a unified framework for generalizable dynamic Gaussian scene reconstruction that reformulates reconstruction as a robust iterative process of optimization and densification.
    - It introduces a self-supervised densification policy with explicit reward signals from global reconstruction gains, plus a geometric regularization mechanism to mitigate irreversible early-stage artifacts.
    - Extensive experiments on PandaSet and Waymo achieve state-of-the-art reconstruction fidelity and strong zero-shot generalization while using fewer primitives than competing baselines.

- [ASTAD: Asymmetric Style Transfer for Synthetic-to-Real Adaptation in Autonomous Driving](https://arxiv.org/abs/2606.29286)
  - Dingyi Yao, Xinqi Zhang, Lihui Peng, Jianming Hu, Danya Yao, Yi Zhang
  - Publish Date: 2026.06.28
  - Code: [ASTAD](https://github.com/Dingyi-Yao/ASTAD)
  - Task: Perception
  - Summary：
    - ASTAD introduces a novel task, Asymmetric Style Transfer for Autonomous Driving, requiring semantically consistent transfer using only labeled synthetic content and unlabeled real-world references.
    - ASTModel is a training-free two-stage framework that extracts a coarse semantic prior from the unlabeled target, followed by dynamic prior refinement and class-consistent style injection during denoising.
    - It significantly outperforms existing methods in downstream perception utility and structural fidelity while achieving a 3.2$\times$ inference speedup, aligning synthetic-to-real adaptation with practical constraints.

- [TrafficAlign: Aligning Large Language Models for Traffic Scenario Generation](https://arxiv.org/abs/2606.29097)
  - Zhi Tu, Liangkun Niu, Tianyi Zhang
  - Publish Date: 2026.06.27
  - Task: Planning
  - Summary：
    - TrafficAlign is an automated framework that synthesizes traffic scenarios based on real-world driving videos, performs data validation, and aligns LLMs with the synthesized scenarios.
    - Traffic scenarios generated by TrafficAlign reveal up to 10.8% more collisions on average across three autonomous driving models than state-of-the-art methods.
    - Fine-tuning these driving models with TrafficAlign-generated scenarios significantly reduced collision rates by 36.1% compared with the original models, and qualitative study using traffic datasets from six geographically diverse regions shows strong alignment with corresponding traffic distributions.

- [MVPruner: Dynamic Token Pruning for Accelerating Multi-view Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2606.27660)
  - Nan Yang, Zhanwen Liu, Linfeng Zhang, Shangyu Xie, Yang Wang, Wenzhuo Zhou, Xiangmo Zhao
  - Publish Date: 2026.06.26
  - Task: VQA
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary：
    - MVPruner is a two-stage adaptive token pruning method for multi-view VLMs in autonomous driving, addressing efficiency issues caused by long visual token sequences.
    - It aligns pruning behavior with dynamic information requirements: the first stage allocates pruning budgets based on view information diversity and retains consistently contributing tokens, while the second stage uses instruction text to guide budget allocation and token selection for task alignment.
    - Experiments on four benchmarks demonstrate superior performance; for example, DriveMM with MVPruner achieves 87.3% FLOPs reduction, 4.97× prefilling speedup, and retains 98.5% accuracy on DriveLM.

- [CascadeOcc: Rethinking 3D Occupancy World Models with Cascaded VQ Representations](https://arxiv.org/abs/2606.27644)
  - Kyumin Hwang, Wonhyeok Choi, Jaeyeul Kim, Jihun Park, Daehee Park, Sunghoon Im
  - Publish Date: 2026.06.26
  - Task: Planning
  - Summary：
    - CascadeOcc is a novel occupancy world model that prioritizes intrinsic structural hierarchy over extrinsic auxiliary modalities for autonomous driving.
    - It integrates a cascaded Vector Quantized (VQ) mechanism into an autoregressive multi-scale framework and uses TimeMixer to capture multi-scale temporal dependencies, forming a dual-hierarchy mechanism in both space and time.
    - Experimental results on 4D occupancy forecasting and motion planning benchmarks demonstrate superior performance among vision-centric approaches.

- [ASSCG: Just-Right Gating over Chattering for Fast-Slow LLM Planning in Autonomous Driving](https://arxiv.org/abs/2606.25509)
  - Sining Ang, Yuan Chen, Liu Haiyan, Xuanyao Mao, Jason Bao, Xuliang, Bingchuan Sun, Yan Wang
  - Publish Date: 2026.06.24
  - Project Page: [ASSCG](https://williamxuanyu.github.io/asscg/)
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuplan.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ASSCG formulates slow-system invocation as a resource-aware sequential decision problem and makes frame-level Query/Cache/Drop decisions to refresh, reuse, or suppress slow guidance.
    - It uses an RWKV backbone for efficient long-horizon gating, trained with supervised fine-tuning followed by GRPO-style compute-aware reinforcement fine-tuning.
    - Applied to AsyncDriver on nuPlan Hard20, it improves score to 67.28 (+2.28) while reducing average end-to-end inference latency by 60%; on a RecogDrive-based dual system evaluated on NAVSIM, it achieves 91.4 PDMS (+0.6) and increases average speed by 25%.

- [Open-Vocabulary BEV Segmentation with 3D-Aware Geometric Constraints](https://arxiv.org/abs/2606.24353)
  - Hojun Choi, Seulbin Hwang, Daejung Kim, Kisung Kim, Hyunjung Shim, Jinhan Lee
  - Publish Date: 2026.06.23
  - Project Page: [Project Page](https://hchoi256.github.io/projects/ovbevseg/)
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces open-vocabulary BEV segmentation (OVBS), leveraging vision-language models to recognize categories beyond the training set while maintaining precise BEV perception and real-time efficiency.
    - Proposes OVBEVSeg, a geometry-aware OVBS framework that enhances Gaussian splatting-based unprojection with three progressive 3D geometric constraints: 2D-to-BEV pseudo-labeling, joint 2D-BEV per-scene optimization, and 3D geometric distillation.
    - Achieves state-of-the-art performance on nuScenes, outperforming closed-set methods by 15.3 mIoU on unseen categories, with 2.5x faster inference and 0.22x memory consumption of projection-based methods.

- [Intend, Reflect, Refine: An Adaptive Multimodal Reflection Framework for Autonomous Driving](https://arxiv.org/abs/2606.22913)
  - Zisheng Chen, Yuping Qiu, Jianhua Han, Tao Tang, Xiuwei Chen, Likui Zhang, Ying-Cong Chen, Hang Xu, Xiaodan Liang
  - Publish Date: 2026.06.22
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - IRR-Drive (Intend, Reflect, Refine), an adaptive multimodal reflection framework for end-to-end autonomous driving that tightly couples high-level reasoning with physical constraints.
    - It first generates a preliminary textual intention and predicts future semantic BEV representations to anticipate interactions, forming a dual-modality (Text + BEV) reflection space for self-correction before final trajectory generation.
    - It constructs reflection-oriented training data and an adaptive reflection reward to select reasoning modes based on scene complexity, achieving state-of-the-art performance on NAVSIM in both PDMS and EPDMS.

- [Active Inference as the Test-Time Scaling Law for Physical AI Agents](https://arxiv.org/abs/2606.22813)
  - Omar Hashash, Christo Kurisummoottil Thomas, Walid Saad, Merouane Debbah, Karl Friston, Adeel Razi
  - Publish Date: 2026.06.22
  - Task: Reasoning
  - Summary：
    - Introduces a test-time scaling law for physical AI agents grounded in active inference, enabling reasoning with world models to generalize to unforeseen scenarios by resolving prediction errors.
    - Formulates policy updates as soft Bayesian inference, yielding a biologically plausible posterior that engages basal ganglia and prefrontal cortex mechanisms, and develops a variational inference solution minimizing free energy bounds.
    - Enables learning beyond training by reinforcing test-time-resolved instances in both policy and world model, with autonomous driving simulations showing robust generalization and over 36% inference efficiency improvement over model-free Q-learning and model-based Bayesian reinforcement learning.

- [BadDreamer: Transferable Backdoor Attacks against Video World Models for Autonomous Driving](https://arxiv.org/abs/2606.21172)
  - Zhe Shuai, Xiaopeng Xie, Yikun Zeng
  - Publish Date: 2026.06.19
  - Task: Prediction
  - Summary：
    - BadDreamer introduces a transferable spatio-temporal backdoor attack targeting the learned transition dynamics of autonomous-driving video world models.
    - It constructs trigger-erasure sequences in which an oncoming yellow delivery rider is visible in observed context frames but erased from future frames, causing the compromised model to hallucinate a clear road when the trigger appears.
    - The corrupted future-aware representation transfers to downstream action modules without directly modifying ego-trajectory labels, inducing unsafe non-evasive waypoint predictions and revealing a representation-level safety risk.

- [Efficient Block-Layer Parallel Inference for Vision-Language-Action on Hybrid Architectures](https://arxiv.org/abs/2608.14586)
  - Haibo HU, Lianming Huang, Qiao Li, Nan Guan, Chun Jason Xue
  - Publish Date: 2026.06.19
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary：
    - Presents a hybrid CPU–GPU inference framework with flexible resource scheduling for autonomous driving VLA models, addressing high inference latency and GPU-side resource pressure on legacy vehicle platforms.
    - Partitions the VLA backbone at block-layer granularity, executing the visual encoder and LLM prefix on the GPU while offloading the LLM suffix to the CPU via a cross-frame asynchronous pipeline.
    - On Bench2Drive, reduces average latency from 521ms to 408.0ms for Orion and from 443ms to 306.2ms for MindDrive; for Orion, estimated peak GPU memory drops from 45GB to 29GB, enabling real-vehicle deployment with Autoware.Universe.

- [Robusto-2: Benchmarking Humans & VLMs for Autonomous Driving in Lima & New York City](https://arxiv.org/abs/2606.20980)
  - Adrian Cespedes, Marcelo Chincha, Dunant Cusipuma, Victor Flores-Benites, David Ortega, Arturo Deza
  - Publish Date: 2026.06.18
  - Task: VQA
  - Datasets: [Robusto-2](https://huggingface.co/datasets/Artificio/robusto-2)
  - Summary：
    - Introduces Robusto-2, a benchmark for evaluating humans and VLMs for autonomous driving in Lima and New York City under a Visual Question Answering (VQA) paradigm.
    - Provides a full factorial analysis with human drivers from Lima, human drivers from New York City, and VLMs on dashcam footage, asking questions across Factual, Ratings, Counterfactual, and Reasoning categories.
    - Finds that humans and VLMs diverge in their responses depending on question type, humans answer similarly regardless of origin, and no strong geography-modulated difference was observed, likely due to the high out-of-distribution nature of the settings.

- [Agentic AutoResearch forSpace Autonomy: An Auditable, LLM-Driven Research Agent for Aerospace Control Problems](https://arxiv.org/abs/2606.20394)
  - Amit Jain, Richard Linares
  - Publish Date: 2026.06.18
  - Task: Planning
  - Summary：
    - AutoResearch, an LLM-driven autonomous research agent for aerospace control problems, coupled with a credibility layer that certifies each reported result against the problem's measured seed noise.
    - The agent iteratively reads a plain-language problem description and run history, proposes a single edit to the training script, executes it, and logs the outcome; no result is credited until it passes seed noise measurement, reseeded verification, and leave-one-out pruning.
    - Applied unchanged to a Clohessy-Wiltshire relative rendezvous and a safety-constrained collision-avoidance docking past a keep-out zone, the audited policy clears the measured seed noise by many standard deviations, while undirected search does not; on docking, undirected search yields no feasible policy, while the learned policy stays outside the keep-out zone on every seed.

- [Lagrange: An Open-Vocabulary, Energy-Based Sparse Framework for Generalized End-to-End Driving](https://arxiv.org/abs/2606.20274)
  - Shihao Ji, HongXi Li, Zihui Song, Mingyu Li
  - Publish Date: 2026.06.18
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [CODA](https://coda-dataset.github.io/)
  - Summary：
    - Lagrange is an open-vocabulary, energy-based sparse framework for generalized end-to-end driving based on Masked Latent Fields (MLF).
    - It uses Vision-Language Models to encode class-agnostic object proposals into continuous semantic visual tokens, with an intent-driven masked cross-attention module to filter irrelevant entities.
    - Decision-making is framed as Lagrangian action minimization over an implicit continuous energy field, enforcing vehicle kinematics and collision avoidance; evaluated on nuScenes and CODA.

- [OmniDrive: An LLM-Choreographed Multi-Agent World Model with Unified Latent Co-Compression for Multi-View Driving Video Generation](https://arxiv.org/abs/2606.17536)
  - Zijie Meng, Yufei Liu, Chengqian Ma, Zhiyu Li, Jiyuan Liu, Wenhua Nie, Bingcai Wei, Shuqin Chen, Weichen Xu, Jiquan Yuan, Miao Zhang
  - Publish Date: 2026.06.16
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Presents DRIVE-CHOREO, an LLM-choreographed multi-agent world model that recasts controllable multi-view video generation as latent choreography, using three Qwen2.5-VL agents for intent parsing, spatial grounding, and cross-view critique.
    - Achieves state-of-the-art multi-view consistency and BEV mAP (21.6) on nuScenes, with a detector trained purely on synthetic data gaining +2.4 NDS on the real validation split.

- [DriveJudge: Rethinking Autonomous Driving Evaluation with Vision-Language Models](https://arxiv.org/abs/2606.17362)
  - Xinglong Sun, Kevin Xie, Jenny Schmalfuss, Despoina Paschalidou, Xiuming Zhang, Sanja Fidler, Kashyap Chitta, Jose M. Alvarez
  - Publish Date: 2026.06.15
  - Task: Evaluation
  - Summary：
    - DriveJudge is a driving evaluation agent that combines rule-grounded evaluation with Vision-Language Model (VLM) reasoning, selectively invoking physically-grounded deterministic rule functions after interpreting environmental context.
    - It introduces two human-aligned benchmark tasks: Driving Quality Classification and Trajectory Preference Selection, and outperforms existing methods like EPDMS and DriveCritic.

- [HOLO-MPPI: Multi-Scenario Motion Planning via Hierarchical Policy Optimization](https://arxiv.org/abs/2606.16480)
  - Youngjae Min, Jovin D'sa, Faizan M. Tariq, David Isele, Navid Azizan, Sangjae Bae
  - Publish Date: 2026.06.15
  - Task: Planning
  - Summary：
    - Introduces HOLO-MPPI, a framework that combines offline high-level policy learning with online low-level MPPI control for multi-scenario motion planning.
    - The high-level policy, trained with a learned world model, generates scenario-robust plans as priors for MPPI, which then refines low-level control in real time.
    - Demonstrated in autonomous driving, HOLO-MPPI outperforms standard MPPI and end-to-end RL baselines while maintaining real-time performance across diverse scenarios.

- [GraphWorld: Long-Horizon Planning with World Models for End-to-End Autonomous Driving](https://arxiv.org/abs/2606.16274)
  - Ziying Song, Caiyan Jia, Lin Liu, Lei Yang, Shengkai Zhang, Feiyang Jia, Fengda Zhao, Peiliang Wu, Shaoqing Xu, Chen Lv, Yadan Luo
  - Publish Date: 2026.06.15
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes GraphWorld, an E2E-AD framework that enhances long-horizon planning through latent world modeling.
    - Introduces Ego-Centric Interaction Graph and World-State-Conditioned Planning to model interactions and safety-aware trajectory planning.
    - Significantly reduces collision rates and improves long-horizon planning performance on Bench2Drive, NAVSIM, and nuScenes.

- [CausalDrive: Real-time Causal World Models for Autonomous Driving](https://arxiv.org/abs/2606.15341)
  - Tianyi Yan, Huan Zheng, Dubing Chen, Meizhi Qu, Yingying Shen, Lijun Zhou, Mingfei Tu, Bing Wang, Guang Chen, Hangjun Ye, Haiyang Sun, Cheng-zhong Xu, Jianbing Shen
  - Publish Date: 2026.06.13
  - Task: Planning
  - Summary：
    - CausalDrive is a controllable, real-time foundation driving world renderer that operates solely on initial front-view frame, ego trajectory, and text prompt.
    - It uses a Context-Forced DMD architecture combining continuous flow-matching with a self-correcting distillation objective to achieve interactive speeds of 12 FPS.
    - It supports downstream applications: generative closed-loop evaluation, large-scale RL post-training via a Video2Reward module, and real-time human-in-the-loop simulation.

- [ParkingTransformer: LLM-Enhanced End-to-End Trajectory Planning for Autonomous Parking](https://arxiv.org/abs/2606.17082)
  - Hauteng Wu, Xu Li, Dong Kong, Zihang Wang, Xieyuanli Chen, Benwu Wang, Wenkai Zhu
  - Publish Date: 2026.06.12
  - Task: Planning
  - Summary：
    - ParkingTransformer leverages multi-view perception and Large Language Models for end-to-end trajectory planning, eliminating the need for dense Bird's-Eye View representations.
    - The framework introduces 3D positional encoding, a fixed-window streaming mechanism, and a coarse-to-fine decoding strategy to enhance spatial reasoning, temporal efficiency, and trajectory precision.
    - Extensive closed-loop experiments in CARLA simulator and real-world vehicle platforms demonstrate high performance (driving score 61.32 in CARLA, 88.70% real-world success rate).

- [ReactSim-Bench: Benchmarking Reactive Behavior World Model Simulation in Autonomous Driving](https://arxiv.org/abs/2606.14058)
  - Zhiyuan Zhang, Yanlun Peng, Jianing Zhang, Xianda Guo, Zehan Huang, Haoran Liu, Qifeng Li, Shaofeng Zhang, Xiaosong Jia, Junchi Yan
  - Publish Date: 2026.06.12
  - Task: Evaluation
  - Summary：
    - Introduces ReactSim-Bench, a benchmark for evaluating reactive capability of behavior world model simulation in autonomous driving, with decoupled agent and AV control using AV behaviors differing from the log.
    - Evaluates safety and rule compliance through collision, map-based, and kinematic feasibility metrics.
    - Constructs 2,636 test scenarios and systematically evaluates state-of-the-art models across multiple architectures including Transformer-based, diffusion-based, and next-token-prediction-based models.

- [RT-VLA: Real-Time Vision-Language-Action Models via Knowledge Distillation](https://arxiv.org/abs/2606.14010)
  - Xiangyu Huang, Zhenlin Hua, Han Zhou, Shounak Sural, Ragunathan Rajkumar
  - Publisher: Carnegie Mellon University
  - Publish Date: 2026.06.12
  - Task: Planning
  - Summary：
    - Proposes RT-VLA, a lightweight distilled VLA model that transfers driving and reasoning capabilities from the state-of-the-art SimLingo teacher through multi-level supervised distillation.
    - Achieves competitive closed-loop driving performance while reducing inference time by 44.8× in vision-only mode and 7.9× in vision+language mode.

- [Multi-Agent Embodied Autonomous Driving: From V2X Information Exchange to Shared World Models](https://arxiv.org/abs/2606.13840)
  - Senkang Hu, Zhengru Fang, Yihang Tao, Zihan Fang, Sam Tak Wu Kwong, Yuguang Fang
  - Publish Date: 2026.06.11
  - Task: Planning
  - Summary：
    - A comprehensive survey of multi-agent embodied autonomous driving through the lens of Shared World Models (SWMs), covering V2X communication, collaborative perception, inter-agent cognition, cooperative planning, end-to-end cooperative driving, and simulation.
    - Identifies key research priorities for multi-agent embodied autonomous driving, including verifiable shared-state maintenance, robust intent and plan alignment, and safe coordinated action under communication, latency, and deployment constraints.

- [VLADriveBench: Evaluating CoT-Action Relationship in VLA for Autonomous Driving](https://arxiv.org/abs/2606.12706)
  - Thach Nguyen, Danhua Guo, Tom Lampo, Fei Wu, Burhan Yaman
  - Publish Date: 2026.06.10
  - Task: Evaluation
  - Summary：
    - VLADriveBench is a framework for evaluating the relationship between chain-of-thought (CoT) reasoning and driving actions in Vision-Language-Action models.
    - It introduces observational metrics (mentioning, hallucination, contradiction, action alignment) combined with a CoT intervention protocol to provide complementary views of the CoT-action relationship.
    - Findings show that high observational alignment does not guarantee causal CoT, and visual salience gates the extent of CoT influence.

- [VLGA: Vision-Language-Geometry-Action Models for Autonomous Driving](https://arxiv.org/abs/2606.12396)
  - Jin Yao, Dhruva Dixith Kurra, Tom Lampo, Zezhou Cheng, Danhua Guo, Burhan Yaman
  - Publish Date: 2026.06.10
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Introduces geometry as a fourth modality (per-pixel pointmap) alongside vision, language, and action, supervised via a regression loss against LiDAR.
    - Achieves state-of-the-art open-loop results on nuScenes (0.50 m L2 error, 0.18% collision rate) and closed-loop driving score of 79.08 on Bench2Drive.

- [DrivingAgent: Design and Scheduling Agents for Autonomous Driving Systems](https://arxiv.org/abs/2606.12236)
  - Zhongyu Xia, Wenhao Chen, Yongtao Wang, Ming-Hsuan Yang
  - Publish Date: 2026.06.10
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes DrivingAgent, a novel agent framework with two phases: a design phase that automates module development by interpreting system architecture and generating code, and a scheduling phase that uses a lightweight LLM trained with reinforcement learning for dynamic real-time orchestration supported by structured memory.
    - Achieves a superior speed-accuracy trade-off on both the nuScenes and Bench2Drive benchmarks, demonstrating effective system design and scheduling for autonomous driving.

- [Task-Aligned Stability Analysis of Vision-Language Models for Autonomous Driving Hazard Detection](https://arxiv.org/abs/2606.11889)
  - Everett Richards
  - Publish Date: 2026.06.10
  - Task: Perception
  - Summary：
    - Studies the relationship between corruption-induced embedding drift and task-aligned hazard score (margin drift) using CLIP-based VLMs for autonomous driving hazard detection.
    - Finds that the correlation is corruption-dependent, with some corruptions causing hazardous decision instability despite small embedding changes.
    - Highlights asymmetric failure modes: most corruptions lead to false negatives (missed hazards), while occlusion triggers false alarms, emphasizing the need for task-aligned robustness benchmarks.

- [Language-Driven Cost Optimization for Autonomous Driving](https://arxiv.org/abs/2606.10974)
  - Diego Martinez-Baselga, Khaled Mustafa, Javier Alonso-Mora
  - Publish Date: 2026.06.09
  - Task: Planning
  - Summary：
    - A language-driven framework for adaptive cost design in autonomous driving, using an LLM to interpret scenario descriptions and user queries to generate parameters for a risk-aware MPPI controller.
    - Incorporates human-in-the-loop validation and iterative refinement based on user feedback to align vehicle behavior with intended requirements.

- [Where Does the Answer Come From? Benchmarking View-Level Visual Evidence Identification in Multi-View MLLMs for Autonomous Driving](https://arxiv.org/abs/2606.09644)
  - Yimu Wang, Yee Man Choi, Barry Zhang, Mozhgan Nasr Azadani, Sean Sedwards, Krzysztof Czarnecki
  - Publish Date: 2026.06.08
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces a benchmark for evaluating evidence-source identification in multi-view MLLMs for autonomous driving, requiring models to identify the supporting camera view and answer the question.
    - Contains 122 conflict-centric question-answer pairs from 73 scenes, spanning causality, counterfactual reasoning, and intent prediction.
    - Evaluates three settings (camera-view selection, oracle QA, and joint prediction) and exposes grounding failures that answer-only evaluation misses.

- [Zero-Shot Semantic Re-Identification for Autonomous Driving: A VLM Baseline Study](https://arxiv.org/abs/2606.09362)
  - Eduardo Borges, Manuel Abreu, Luís Garrote, Urbano J. Nunes
  - Publish Date: 2026.06.08
  - Task: Perception
  - Summary：
    - Proposes a zero-shot pipeline using Vision-Language Models (VLMs) to generate structured semantic descriptions for re-identifying traffic participants in autonomous driving.
    - Provides an initial benchmark for language-based re-identification, showing retrieval performance comparable to supervised CNN baselines with greater interpretability.
    - Reveals challenges including attribute inconsistency across viewpoints and limited fine-grained discrimination between visually similar instances.

- [BLUE: Toward Better Language Use in Efficient Vision-Language-Action Models for Autonomous Driving](https://arxiv.org/abs/2606.08684)
  - George Ling, Lijin Yang, Hao Yang, Zhongzhan Huang
  - Publish Date: 2026.06.07
  - Code: [BLUE](https://github.com/George-Ling3/BLUE)
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - BLUE employs a lightweight gate that decides per frame whether to generate language or predict actions, reducing unnecessary computation.
    - It achieves state-of-the-art performance on Bench2Drive (76.2% success rate) and Longest6 v2 (36 driving score) with a 2.54x inference speedup.
    - The method requires no additional human annotation or backbone modification, making it a practical and efficient approach for language-augmented autonomous driving.

- [DriveReward: A Comprehensive Dataset and Generative Vision-Language Reward Model for Autonomous Driving](https://arxiv.org/abs/2606.08525)
  - Qimao Chen, Fang Li, Yuechen Luo, Zehan Zhang, Haiyang Sun, Fangzhen Li, Bing Wang, Guang Chen, Yang Ji, Jiong Deng, Hongwei Xie, Hangjun Ye, Long Chen, Yi Zhang
  - Publish Date: 2026.06.07
  - Task: Evaluation
  - Summary：
    - Introduces DriveReward, a reasoning trajectory evaluation dataset with counterfactual driving behaviors for autonomous driving.
    - Proposes a specialized 1B Vision-Language Reward Model that outperforms larger VLMs on task-specific reward alignment.
    - Validates the reward model via RL finetuning and multi-modal trajectory scoring, achieving comparable performance to rule-based methods in open-loop and closed-loop evaluation.

- [LUNA-AD: Lightweight Uncertainty-Aware Language Model with Lifelong Learning for Autonomous Driving](https://arxiv.org/abs/2606.08470)
  - Ruoyu Yao, Pei Liu, Ruiguo Zhong, Mingxing Peng, Rui Yang, Jun Ma
  - Publish Date: 2026.06.07
  - Task: Perception
  - Datasets: [nuPlan](https://www.nuplan.org/)
  - Summary：
    - Proposes LUNA-AD, a lightweight uncertainty-aware language model with lifelong learning for autonomous driving, featuring a tri-system architecture that reconciles complex multimodal behavioral reasoning, efficient deployment, and continual refinement.
    - Utilizes a multi-agent analytical system to generate uncertainty-aware decision-making demonstrations, a dual-head lightweight heuristic model for unified inference, and a reflection-driven lifelong learning mechanism to enhance driving robustness.

- [PLAN-S: Bridging Planning with Latent Style Dynamics for Autonomous Driving World Models](https://arxiv.org/abs/2606.06014)
  - Xiaoyun Qiu, Jingtao He, Yijie Chen, Yusong Huang, Haotian Wang, Yixuan Wang, Xinhu Zheng
  - Publish Date: 2026.06.04
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - PLAN-S decodes a style-conditioned, four-channel semantic cost map from the latent representation to address the compactness-controllability dilemma in latent world model-based planning.
    - It introduces two host-side interfaces (attention-level fusion for regression planners and reward-level fusion for anchor-score planners) enabling explicit risk, drivability, and style modulation.
    - On nuScenes, PLAN-S reduces average L2 to 0.55 m and achieves a 42% relative reduction in 3 s collision rate; on NAVSIM, the rule-cost variant reaches 89.4 PDMS.

- [Discrete-WAM: Unified Discrete Vision-Action Token Editing for World-Policy Learning](https://arxiv.org/abs/2606.05645)
  - Ziyang Yao, Haochen Liu, Yuncheng Jiang, Zeyu Zhu, Zibin Guo, Jingru Wang, Tianle Liu, Jianwei Cui, Kuiyuan Yang, Hongwei Xie, Jingwei Zhao, Guang Chen, Hangjun Ye
  - Publish Date: 2026.06.04
  - Task: Planning
  - Summary：
    - Introduces Discrete-WAM, a unified discrete vision-action world-policy framework that represents visual observations, future states, high-level decisions, and ego actions within a shared token space.
    - Jointly trains world modeling, world-policy modeling, and policy modeling through multi-task and multi-stage pretraining, enabling action-conditioned future prediction to support policy generation.
    - Decomposes policy generation into hierarchical decision prediction and parallel action-token editing, achieving strong planning performance with support for controllable future generation, counterfactual evaluation, and efficient parallel decoding.

- [EvoDrive: Pareto Evolution for Safety-Critical Autonomous Driving via Self-Improving LLM Agents](https://arxiv.org/abs/2606.03678)
  - Tong Nie, Yuewen Mei, Yihong Tang, Junlin He, Jie Deng, Jian Sun, Wei Ma
  - Publish Date: 2026.06.02
  - Task: Planning
  - Summary：
    - EvoDrive is an automated LLM-based agentic evolution framework for multi-objective scenario generation in autonomous driving, using a simulator-grounded actor-critic architecture.
    - It maintains a Pareto archive to balance adversariality and realism, and demonstrates expanded Pareto frontiers and valuable scenario generation on MetaDrive and CARLA.

- [NVIDIA OmniDreams: Real-Time Generative World Model for Closed-Loop Autonomous Vehicle Simulation](https://arxiv.org/abs/2606.03159)
  - NVIDIA, :, Aarti Basant, Amlan Kar, Despoina Paschalidou, Fangyin Wei, Francesco Ferroni, Guillermo Garcia Cobo, Haithem Turki, Huan Ling, Jaewoo Seo, James Lucas, Jay Zhangjie Wu, Jialiang Wang, Jonathan Lorraine, Jun Gao, Kai He, Katarina Tothova, Kevin Xie, Michał Tyszkiewicz, Qi Wu, Riccardo de Lutio, Ruilong Li, Sanja Fidler, Seung Wook Kim, Tianchang Shen, Tianshi Cao, Tobias Pfaff, William Lew, Xindi Wu, Xuanchi Ren, Yifan Lu, Yuxuan Zhang, Zan Gojcic, Zian Wang
  - Publisher: NVIDIA
  - Publish Date: 2026.06.02
  - Task: Generation
  - Summary：
    - OmniDreams is a foundation generative world model mid- and post-trained from the Cosmos diffusion model to autoregressively generate action-conditioned videos in real time for closed-loop autonomous vehicle simulation.
    - It synthesizes complex unobserved phenomena such as extreme weather and unpredictable dynamic agent behaviors, and acts as a responsive, reactive environment for training and evaluating driving policies.

- [GeoDrive-Bench: Benchmarking Region-Specific Multimodal Reasoning in Autonomous Driving](https://arxiv.org/abs/2606.02774)
  - Yingzi Ma, Chaowei Xiao, Ming Jiang
  - Publish Date: 2026.06.01
  - Task: Evaluation
  - Summary：
    - Introduces GeoDrive-Bench, a benchmark with 5,053 human-validated QA pairs across six countries to evaluate VLMs' geo-culturally grounded driving reasoning.
    - Covers four driving tasks: perception, prediction, planning, and region reasoning, requiring models to infer correct behavior from visual evidence and local conventions.
    - Proposes a distillation algorithm to inject region-specific traffic-rule knowledge into VLMs, improving geo-cultural reasoning across regions.

- [Unified Driving Tokens: Representation- and Geometry-Guided Discrete Tokenizer for Driving World Models and Planning](https://arxiv.org/abs/2606.01935)
  - Ziyang Yao, Zeyu Zhu, YunCheng Jiang, Zibin Guo, Huijing Zhao
  - Publish Date: 2026.06.01
  - Task: Perception, Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Presents a representation-guided and geometry-enhanced discrete tokenizer for driving world models and planning, learning tokens under joint supervision.
    - Aligns discrete bottleneck with frozen DINO features for representation consistency while preserving appearance, and injects geometric cues via depth and pose supervision.

- [DriveAnchor: Progressive Anchor-based Flow Learning for Autonomous Driving Planning](https://arxiv.org/abs/2606.00519)
  - Limin Yan, Haoyun Tang, Yutao Qiu, Hongqing Liu, Haoyu Xu
  - Publish Date: 2026.05.30
  - Task: Planning
  - Summary：
    - DriveAnchor is a three-stage framework for autonomous driving planning that achieves behavioral diversity, controllability, and safety.
    - It uses Demonstration Flow Pretraining with a vocabulary of 2,398 trajectory shapes, Guided Flow Post-training with an Energy Field for controllability, and Reward-Refined Flow Fine-tuning using zeroth-order reinforcement learning.
    - The method reduces near-range collision rates by 89% and improves mean reward by 32% without imitation accuracy degradation, validated through real-world vehicle testing.

- [StressDream: Steering Video World Models for Robust Policy Evaluation and Improvement](https://arxiv.org/abs/2606.00267)
  - Junwon Seo, Sushant Veer, Ran Tian, Wenhao Ding, Apoorva Sharma, Karen Leung, Edward Schmerling, Marco Pavone, Andrea Bajcsy
  - Publish Date: 2026.05.29
  - Project Page: [StressDream](https://junwon.me/StressDream/)
  - Task: Evaluation
  - Summary：
    - StressDream steers video world model imaginations toward high-impact yet plausible outcomes by optimizing initial noise of diffusion-based world models.
    - It uses a semantic objective with a Vision-Language Model and a plausibility objective to avoid out-of-distribution noise.
    - Demonstrates on autonomous driving and robotic manipulation for robust policy evaluation and improvement.

- [nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving](https://arxiv.org/abs/2605.31572)
  - Zhiyu Huang, Johnson Liu, Rui Song, Zewei Zhou, Ruining Yang, Yun Zhang, Tianhui Cai, Hanyin Zhang, Mingxuan Gao, Valeria Xu, Jiali Chen, Yishan Shen, Yiluan Guo, Tony, Qi, Jiaqi Ma
  - Publish Date: 2026.05.29
  - Task: Reasoning
  - Summary：
    - nuReasoning is a large-scale real-world dataset and benchmark for reasoning-centric autonomous driving, containing 20,000 clips with human-verified reasoning annotations.
    - It supports both reasoning evaluation and planning evaluation, enabling direct study of how reasoning supervision affects driving performance.
    - Experiments show that fine-tuning VLMs on nuReasoning improves driving-specific question answering and incorporating reasoning supervision into VLA training improves planning performance.

- [IDOL: Inverse-Dynamics-Guided Future Prediction for End-to-End Autonomous Driving](https://arxiv.org/abs/2605.31476)
  - Chenghao Zhang, Timin Li, Dongmei Li
  - Publish Date: 2026.05.29
  - Task: Prediction
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - IDOL proposes an inverse-dynamics-guided future prediction framework for world-model-based end-to-end planning in latent BEV space.
    - It uses an inverse dynamics model to decode transition-aware trajectory features from predicted future latent states, turning future forecasting into actionable planning guidance.
    - Experiments on NAVSIM v1 and v2 benchmarks show state-of-the-art performance.

- [Before Parc Fermé: RL-Time Pruning for Efficient Embodied LLMs in Autonomous Driving](https://arxiv.org/abs/2605.31256)
  - Luca Benfenati, Ali Azimi, Matteo Risso, Fabio Carapellese, Daniele Jahier Pagliari, Alessio Burrello
  - Publish Date: 2026.05.29
  - Task: Reasoning
  - Summary：
    - Proposes BPF, a pruning strategy performed during reinforcement learning to compress embodied LLM controllers, allowing pruning decisions to account for task-specific supervision and closed-loop feedback.
    - Introduces two variants: BPF-RL and BPF-SFT/RL, which iteratively prune at different training stages to achieve target compression ratios.
    - Evaluates on RobotxR1 autonomous-driving pipeline, demonstrating superior task-performance vs. memory/throughput trade-offs, with up to 27% decode throughput improvement on Jetson AGX Orin.

- [Does Visual Information Play a Decisive Role in Vision-Language-Action Model Driving Behavior?](https://arxiv.org/abs/2605.31041)
  - Jingtao He, Hongliang Lu, Xiaoyun Qiu, Yixuan Wang, Xinhu Zheng
  - Publish Date: 2026.05.29
  - Task: Perception
  - Summary：
    - Introduces a structured multi-level visual perturbation framework to analyze visual-behavior dependency in VLA-based driving models.
    - Framework organizes controlled visual perturbations along three complementary dimensions: channel-level degradation, information-level disruption, and structure-level modification.
    - Evaluated on open-loop trajectory prediction and interactive closed-loop safety evaluation, revealing evaluation-dependent dependency patterns and uneven visual grounding.

- [World Models: A Comprehensive Survey of Architectures, Methodologies, Reasoning Paradigms, and Applications](https://arxiv.org/abs/2606.00133)
  - Arif Hassan Zidan, Yi Pan, Hanqi Jiang, Ruiyu Yan, Wei Ruan, Zihao Wu, Lifeng Chen, Weihang You, Xinliang Li, Bowen Chen, Huawen Hu, Peilong Wang, Sizhuang Liu, Jing Zhang, Siyuan Li, Zhengliang Liu, Yu Bao, Lin Zhao, Lichao Sun, Dajiang Zhu, Xiang Li, Jinglei Lv, Quanzheng Li, Wei Liu, Tianming Liu, Wei Zhang
  - Publish Date: 2026.05.28
  - Summary：
    - Presents a comprehensive multi-axis taxonomy for world models across architecture, methodology, reasoning, and application domains.
    - Traces the evolution from early cognitive-science foundations to milestone systems and highlights recent convergence of chain-of-thought reasoning with world-model imagination.

- [SARAD: LLM-Based Safety-Aware Hybrid Reinforcement Learning with Collision Prediction for Autonomous Driving](https://arxiv.org/abs/2605.28583)
  - Kangyu Wu, Peng Cui, Guoxi Chen, Ya Zhang
  - Publish Date: 2026.05.27
  - Task: Prediction, Planning
  - Summary：
    - SARAD substitutes the random exploration of DRL with RAG-enhanced, LLM-guided decisions sourced from a dynamic expert knowledge repository.
    - An attention discriminator is proposed to integrate the prior knowledge of LLMs into DRL policy optimization.
    - A collision predictor module, fine-tuned with historical collision data, is further designed to improve vehicle safety.

- [DriveWAM: Video Generative Priors Enable Scalable World-Action Modeling for Autonomous Driving](https://arxiv.org/abs/2605.28544)
  - Chen Shi, Jinrui Xu, Shaoshuai Shi, Kehua Sheng, Bo Zhang, Li Jiang
  - Publish Date: 2026.05.27
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveWAM adapts a pretrained video diffusion transformer into an autoregressive video-action policy, preserving video-generation architecture for action generation.
    - Introduces scene-evolving driving guidance with a frozen VLM for chunk-specific semantic intent, and selective KV memory for bounded long-horizon rollout.
    - Achieves strong planning performance on NAVSIM and PhysicalAI-Autonomous-Vehicles benchmark, with data-scaling study confirming scaling potential.

- [TPS-Drive: Task-Guided Representation Purification for VLM-based Autonomous Driving](https://arxiv.org/abs/2605.27038)
  - Jiaxiang Li, Yumao Liu, Ke Ma
  - Publish Date: 2026.05.26
  - Task: Perception, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes TPS-Drive, a framework centered on Task-Guided Representation Purification to mitigate spatial hallucinations and representation interference in VLM-based autonomous driving.
    - Introduces an Agent-Centric Tokenizer with task-guided vector quantization, supervised by a frozen 3D detection head, to reallocate codebook capacity from static backgrounds to dynamic agents.
    - Optimized via a progressive three-stage training paradigm with reward-driven refinement, achieving state-of-the-art safety on NAVSIM benchmarks and reduced collision rates in nuScenes.

- [Decision-Making with Lightweight Confidence-Aware Language Model for Autonomous Driving](https://arxiv.org/abs/2605.25393)
  - Ruoyu Yao, Ruiguo Zhong, Pei Liu, Mingxing Peng, Rui Yang, Jun Ma
  - Publish Date: 2026.05.25
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - Proposes a lightweight confidence-aware language model for autonomous driving decision-making, leveraging a multi-agent collaborative workflow for demonstration generation.
    - Employs confidence-aware fine-tuning with Retrieval Augmented Generation (RAG) to distill knowledge into a dual-head lightweight model.
    - Achieves state-of-the-art success rates on the nuPlan benchmark while maintaining low inference latency.

- [PEDESTRIANQA: A Benchmark for Vision-Language Models on Pedestrian Intention and Trajectory Prediction](https://arxiv.org/abs/2605.24562)
  - Naman Mishra, Shankar Gangisetty, C. V. Jawahar
  - Publish Date: 2026.05.23
  - Task: Evaluation
  - Summary：
    - Introduces PedestrianQA, a large-scale video-based dataset that formulates pedestrian intention and trajectory prediction as question-answering tasks with structured rationales.
    - Demonstrates that finetuning state-of-the-art VLMs on PedestrianQA significantly improves intention classification, trajectory forecasting accuracy, and the quality of explanatory rationales.

- [SparseWorld: Enhancing End-to-End Autonomous Driving via World Models with Sparse Scene Representation](https://arxiv.org/abs/2605.24354)
  - Ruoyu Wang, Jingke Wang, Yukai Ma, Yuehao Huang, Shuangming Lei, Guanglin Xu, Aixue Ye, Yong Liu
  - Publish Date: 2026.05.23
  - Project Page: [SparseWorld](https://wryzju.github.io/SparseWorld/)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes SparseWorld, a lightweight world model that predicts only critical scene layout via autoregressive rollout of future map elements and agents, reducing computational cost.
    - Uses a Sparse Dreamer with joint temporal-spatial attention to anticipate future instances, refining motion prediction and trajectory planning.
    - Achieves state-of-the-art open-loop planning on nuScenes (0.05% collision rate) and significantly outperforms baselines in closed-loop on Bench2Drive.

- [D2-V2X: Depth-Driven Cooperative V2X Reasoning for Autonomous Driving](https://arxiv.org/abs/2605.24098)
  - Kevin Richard, Alphin Varghese, Colin Pham, David Oh, Srijan Das
  - Publish Date: 2026.05.22
  - Code: [D2-V2X](https://github.com/KevinRichard1/D2-V2X)
  - Task: Evaluation
  - Summary：
    - Introduces D2-V2X, a spatially-aware Question-Rationale-Answer (QRA) benchmark with 8,500 triplets from multimodal vehicle and infrastructure sensors.
    - Establishes a baseline that aligns 3D LiDAR features with VLM latent space, using Chain-of-Thought rationales to explicitly articulate spatial relations, achieving 24.4% recall in identifying occluded hazards and reducing spatial estimation error by 77%.

- [ChainFlow-VLA: Causal Flow Planning with Vision-Language Models](https://arxiv.org/abs/2605.23270)
  - Xiyang Wang, Xinlin Wang, Tingguang Zhou, Gong Chen, Xingtai Gui, Zhi Xu, Xiaolei Wu, Feiyang Tan, Hangning Zhou, Mu Yang
  - Publish Date: 2026.05.22
  - Code: [ChainFlow-VLA](https://github.com/AFARI-Research/ChainFlow-VLA)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ChainFlow-VLA unifies causal generation and global refinement within a unified probabilistic framework for end-to-end autonomous driving.
    - It formulates planning as a mixture over AR-induced modes and learns VLM-conditioned residual distributions, achieving robust planning in ambiguous and long-tail scenarios.
    - The approach achieves a state-of-the-art score of 94.85 on the NAVSIM v1 leaderboard, matching human-level performance.

- [DRIVESPATIAL: A Benchmark for Spatiotemporal Intelligence in VLMs for Autonomous Driving](https://arxiv.org/abs/2605.23176)
  - Hao Vo, Khoa Vo, Phu Loc Nguyen, Sieu Tran, Duc Minh Nguyen, Ngo Xuan Cuong, Gladys Gawugah, Sreevenkata Anjani Tishita Godavarthi, Chase Rainwater, Nghi D. Q. Bui, Anh Nguyen, Duy Minh Ho Nguyen, Ngan Le
  - Publish Date: 2026.05.22
  - Task: Evaluation
  - Summary：
    - DriveSpatial is a benchmark of 15.6K human-verified QA pairs across 20 tasks from five large-scale AD datasets, evaluating four abilities: Cognitive Scene Construction, Multi-view Relational Understanding, Temporal Reasoning, and Generalization.
    - It reveals a substantial human-model gap, with the strongest model trailing humans by 28.4 points, and shows that explicit BEV grounding consistently improves performance, indicating current VLMs lack the scene-construction ability needed for reliable spatiotemporal driving intelligence.

- [LVDrive: Latent Visual Representation Enhanced Vision-Language-Action Autonomous Driving Model](https://arxiv.org/abs/2605.22089)
  - Xiaodong Mei, Diankun Zhang, Hongwei Xie, Guang Chen, Hangjun Ye, Dan Xu
  - Publish Date: 2026.05.21
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Introduces a future scene prediction task entirely in high-level latent space under auxiliary supervision from a pretrained vision backbone, avoiding inefficient pixel-level reconstruction.
    - Jointly models future scene and motion prediction within a unified embedding space, processed in a single forward pass for future-aware reasoning.
    - Designs a two-stage trajectory decoding strategy that leverages learned latent future representations to refine trajectory generation, achieving significant improvements on the Bench2Drive benchmark.

- [Lost in Fog: Sensor Perturbations Expose Reasoning Fragility in Driving VLAs](https://arxiv.org/abs/2605.21446)
  - Abhinaw Priyadershi, Jelena Frtunikj
  - Publish Date: 2026.05.20
  - Task: Perception
  - Summary：
    - Conducted a controlled perturbation study of Vision-Language-Action robustness in autonomous driving, evaluating across 1,996 scenarios under eight sensor perturbations.
    - Found that reasoning consistency (Chain-of-Causation) is a high-fidelity indicator of trajectory reliability, with trajectory deviation spiking 5.3× when explanations change.
    - Established CoC consistency as a quantitative proxy for planning safety, motivating reasoning-based runtime monitoring for safer VLA deployment.

- [Distill to Think, Foresee to Act: Cognitive-Physical Reinforcement Learning for Autonomous Driving](https://arxiv.org/abs/2605.21139)
  - Yang Wu, Qiang Meng, Zhaojiang Liu, Youquan Liu, Jian Yang, Jin Xie
  - Publish Date: 2026.05.20
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CoPhy, a Cognitive-Physical reinforcement learning framework for autonomous driving, distilling VLM knowledge into BEV encoder and building an auto-regressive world model.
    - It uses GRPO with a dual-reward mechanism: physical reward from BEV rollouts and cognitive reward from language-aligned scorer.
    - Achieves state-of-the-art on NAVSIM v1 and v2 benchmarks and enables safer driving via cognitively informed scene compliance.

- [Bridging Structure and Language: Graph-Based Visual Reasoning for Autonomous Road Understanding](https://arxiv.org/abs/2605.20942)
  - Lena Wild, Katie Z Luo, Marco Pavone
  - Publish Date: 2026.05.20
  - Task: Perception
  - Summary：
    - Introduces Combined Road Substrate (CRS), a graph-grounded framework that integrates geometric road structure and open-vocabulary semantics for structured road reasoning.
    - Demonstrates that training small vision-language models with as few as 20-80 CRS-enriched scenes yields stable gains in compositional reasoning, revealing that structured supervision is key rather than model scale.

- [VL-DPO: Vision-Language-Guided Finetuning for Preference-Aligned Autonomous Driving](https://arxiv.org/abs/2605.20082)
  - Zhefan Xu, Ghassen Jerfel, Marina Haliem, Qi Zhao, Jeonhyung Kang, Khaled S. Refaat
  - Publish Date: 2026.05.19
  - Task: Planning
  - Datasets: [Waymo Open End-to-End Driving Dataset](https://waymo.com/open/)
  - Summary：
    - VL-DPO leverages a Vision-Language Model as a zero-shot reasoner to automatically generate preference pairs from a pretrained model's rollouts, then finetunes the model via Direct Preference Optimization.
    - The framework aligns ego-vehicle motion forecasting models with human preferences, achieving an 11.94% increase in rater feedback score and a 10.01% reduction in average displacement error.

- [Beyond Imitation: Learning Safe End-to-End Autonomous Driving from Hard Negatives](https://arxiv.org/abs/2605.19771)
  - Junli Wang, Zhihua Hua, Xueyi Liu, Zebin Xing, Haochen Tian, Kun Ma, Hangjun Ye, Guang Chen, Long Chen, Qichao Zhang
  - Publish Date: 2026.05.19
  - Task: Perception, Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - BeyondDrive, a failure-aware imitation learning framework for end-to-end autonomous driving that jointly learns from successful and failed driving behaviors.
    - Introduces flow matching-based negative trajectory generator to synthesize safety-critical trajectories, diversity-aware sampling to cover diverse failure modes, and Repulsive Distance Loss to establish discriminative safety boundaries.
    - Achieves 89.7 PDMS on NAVSIMv1 closed-loop benchmark, outperforming prior state-of-the-art, and demonstrates strong zero-shot transferability on HUGSIM.

- [HEAT: Heterogeneous End-to-End Autonomous Driving via Trajectory-Guided World Models](https://arxiv.org/abs/2605.19631)
  - Hoonhee Cho, Giwon Lee, Jae-Young Kang, Hyemin Yang, Heejun Park, Kuk-Jin Yoon
  - Publish Date: 2026.05.19
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org), [NAVSIM](https://github.com/autonomousvision/navsim), [Waymo](https://waymo.com/open/)
  - Summary：
    - Proposes a trajectory-driven learning paradigm that organizes training around planning trajectories to capture domain-invariant representations of driving intent.
    - Incorporates a world model that predicts future latent features conditioned on ego actions, improving feature consistency and mitigating domain-induced biases.
    - Demonstrates that a single unified model can be trained on heterogeneous datasets (nuScenes, NAVSIM, Waymo) while maintaining strong performance within each domain.

- [SafeAlign-VLA: A Negative-Enhanced Safe Alignment Framework for Risk-Aware Autonomous Driving](https://arxiv.org/abs/2605.19524)
  - Kefei Tian, Yuansheng Lian, Kai Yang, Xiangdong Chen, Shen Li
  - Publish Date: 2026.05.19
  - Task: Perception
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - SafeAlign-VLA introduces a negative-enhanced safe alignment framework for Vision-Language-Action (VLA) models, incorporating negative data into both supervised fine-tuning and reinforcement learning.
    - A counterfactual safety pairing paradigm generates structured safety labels and counterfactual positive trajectories from risky scenarios, enabling the model to understand risky behaviors and safety boundaries.
    - Two-stage training is employed: negative-enhanced supervised fine-tuning for failure feedback and trajectory correction, followed by anchor-based group relative policy optimization (AGRO) that uses positive and negative trajectories as contrastive anchors to penalize high-risk behaviors.

- [Xiaomi EV World Model: A Joint World Model Integrating Reconstruction and Generation for Autonomous Driving](https://arxiv.org/abs/2605.18137)
  - Lijun Zhou, Hongcheng Luo, Zhenxin Zhu, Cheng Chi, Mingfei Tu, Kaixin Xiong, Lei Gong, Zhanqian Wu, Zehan Zhang, Fangzhen Li, Hao Li, Yingying Shen, Jiale He, Haohui Zhu, Shan Zhao, Kai Wang, Zhiwei Zhan, Yuechuan Pu, Kaiyuan Tan, Ruiling Yang, Xianqi Wang, Tianyi Yan, Jiawei Zhou, Lei Zhang, Jingyang Zhao, Xi Zhou, Chitian Sun, Chenming Wu, Jiong Deng, Hongwei Xie, Ming Lu, Kun Ma, Long Chen, Guang Chen, Hangjun Ye, Bing Wang, Haiyang Sun
  - Publisher: Xiaomi EV
  - Publish Date: 2026.05.18
  - Task: Generation
  - Summary：
    - Proposes a unified technical system for world models in autonomous driving, comprising world representation (WorldRec) and world generation (WorldGen).
    - WorldRec uses feed-forward reconstruction with sparse scene queries to produce compact 3D Gaussian scene representations, while WorldGen enables high-quality causal video generation with few denoising steps.
    - The Joint World Model (JWM) integrates both modules to enhance generation stability, cross-frame consistency, and visual fidelity for closed-loop simulation and end-to-end training.

- [GEM: Gaussian Evolution Model for Occupancy Forecasting and Motion Planning](https://arxiv.org/abs/2605.17682)
  - Cheng Chen, Hao Huang, Saurabh Bagchi
  - Publish Date: 2026.05.17
  - Task: Prediction, Planning
  - Summary：
    - Proposes GEM, a Gaussian Evolution Model for non-autoregressive occupancy world modeling, representing driving scenes as explicit continuous 4D Gaussian primitives with learned dynamics.
    - Enables direct querying of Gaussian world representation at arbitrary timestamps for efficient full-horizon forecasting and supports motion planning by predicting future ego trajectories.
    - Achieves state-of-the-art future semantic occupancy forecasting and strong motion planning performance with flexible temporal querying.

- [CLAP: Contrastive Latent-space Prompt Optimization for End-to-end Autonomous Driving](https://arxiv.org/abs/2605.17284)
  - Ruiyang Zhu, Yuehan He, Boyuan Zheng, Zesen Zhao, Ahmad Chalhoub, Qingzhao Zhang, Z. Morley Mao
  - Publish Date: 2026.05.17
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CLAP introduces a contrastive latent-space prompt optimization framework for end-to-end autonomous driving, enhancing performance in long-tail scenarios.
    - The method uses per-roadblock soft prompts optimized via contrastive learning and directionally regularized optimization, improving planning error on challenging frames without regressing normal frames.
    - Validated on NAVSIM benchmark with various VLA backbones, achieving 24% reduction in challenging scenario planning error.

- [PCASim: Promptable Closed-loop Adversarial Simulation for Urban Traffic Environment](https://arxiv.org/abs/2605.15654)
  - Chuancheng Zhang, Zhenhao Wang, Kaizheng Li, Yaran Lin, Qiang Guo, Bin Jiang
  - Publish Date: 2026.05.15
  - Project Page: [PCASim](https://zhenhaooo.github.io/PCASim.github.io/)
  - Task: Generation
  - Summary：
    - PCASim introduces a promptable closed-loop adversarial simulation framework for urban traffic, integrating rule-based filtering, knowledge retrieval, and large language models to generate safety-critical scenarios.
    - The framework employs reinforcement learning to train diverse vehicle behaviors, enriching scenario diversity and realism, achieving improvements in domain-specific language accuracy, scenario transformation success rate, and obstacle-avoidance capability.

- [Learning Direct Control Policies with Flow Matching for Autonomous Driving](https://arxiv.org/abs/2605.14832)
  - Marcello Ceresini, Federico Pirazzoli, Andrea Bertogalli, Lorenzo Cipelli, Filippo D'Addeo, Anthony Dell'Eva, Alessandro Paolo Capasso, Alberto Broggi
  - Publish Date: 2026.05.14
  - Project Page: [DirectControlFlowMatching](https://marcelloceresini.github.io/DirectControlFlowMatching)
  - Task: Planning
  - Summary：
    - Presents a flow-matching planner that directly outputs control trajectories (acceleration and curvature) conditioned on a BEV raster, enabling low-latency inference via ODE integration.
    - Trained on urban simulator data and tested in closed-loop on in-distribution and out-of-distribution scenarios (highways, unseen cities), demonstrating reliable generalization attributed to the BEV representation and flow-matching formulation.

- [EponaV2: Driving World Model with Comprehensive Future Reasoning](https://arxiv.org/abs/2605.14696)
  - Jiawei Xu, Zhizhou Zhong, Zhijian Shu, Mingkai Jia, Mingxiao Li, Jia-Wang Bian, Qian Zhang, Kaicheng Zhang, Jin Xie, Jian Yang, Wei Yin
  - Publish Date: 2026.05.14
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes EponaV2, a driving world model that forecasts comprehensive future representations (geometry & semantics) to enhance planning without relying on expensive manual annotation.
    - Introduces a flow matching group relative policy optimization mechanism, inspired by LLM training, to further improve planning accuracy.
    - Achieves state-of-the-art performance on three NAVSIM benchmarks among perception-free models.

- [MAPLE: Latent Multi-Agent Play for End-to-End Autonomous Driving](https://arxiv.org/abs/2605.14201)
  - Rajeev Yasarla, Deepti Hegde, Hsin-Pai Cheng, Shizhong Han, Yunxiao Shi, Meysam Sadeghigooghari, Hanno Ackermann, Litian Liu, Pranav Desai, Fatih Porikli, Mohammad Ghavamzadeh, Hong Cai
  - Publish Date: 2026.05.13
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - MAPLE introduces a latent-space multi-agent rollout framework for reactive, closed-loop training of VLA-based end-to-end motion planners, enabling independent control of ego and traffic agents over multi-step horizons.
    - The two-stage training pipeline combines supervised fine-tuning on latent rollouts with reinforcement learning using global/agent-specific rewards and diversity rewards, achieving state-of-the-art performance on Bench2Drive without external simulators.

- [MindVLA-U1: VLA Beats VA with Unified Streaming Architecture for Autonomous Driving](https://arxiv.org/abs/2605.12624)
  - Yuzhou Huang, Benjin Zhu, Hengtong Lu, Victor Shea-Jay Huang, Haiming Zhang, Wei Chen, Jifeng Dai, Yan Xie, Hongsheng Li
  - Publish Date: 2026.05.12
  - Task: Planning
  - Datasets: [WOD-E2E](https://waymo.com/open/)
  - Summary：
    - First unified streaming VLA architecture for autonomous driving, producing autoregressive language tokens and flow-matching continuous action trajectories in a single forward pass over a shared representation.
    - Streaming design processes driving video framewise with a learned memory channel for temporal context, enabling smooth trajectory evolution without redundant multi-frame VLM modeling.
    - Surpasses experienced human drivers on the long-tail WOD-E2E benchmark for the first time (8.20 RFS vs. 8.13 GT RFS) and achieves state-of-the-art planning ADEs over prior VA/VLA methods with throughput matching VA-class models.

- [Action Emergence from Streaming Intent](https://arxiv.org/abs/2605.12622)
  - Pengfei Jing, Victor Shea-Jay Huang, Hengtong Lu, Jifeng Dai, Xie Yan, Benjin Zhu
  - Publish Date: 2026.05.12
  - Task: Planning
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary：
    - Formalizes action emergence as generating physically feasible, semantically appropriate, safety-compliant actions via scene-conditioned reasoning, rather than retrieval or interpolation.
    - Introduces Streaming Intent, a mechanism with continuous chain-of-thought and temporal streaming across clips, realized in the SI model using autoregressive intent decoding and flow-matching action head.
    - Achieves competitive performance on the Waymo End-to-End benchmark (RFS 7.96 val, 7.74 test) and demonstrates intent-faithful controllability without pre-built trajectory banks.

- [C-CoT: Counterfactual Chain-of-Thought with Vision-Language Models for Safe Autonomous Driving](https://arxiv.org/abs/2605.10744)
  - Kefei Tian, Yuansheng Lian, Kai Yang, Xiangdong Chen, Shen Li
  - Publish Date: 2026.05.11
  - Task: Planning
  - Datasets: [DeepAccident-CCoT](https://deepaccident.github.io/)
  - Summary：
    - Proposes a counterfactual chain-of-thought (C-CoT) framework that decomposes driving decisions into five stages, including counterfactual risk reasoning with a meta-action evaluation tree.
    - Achieves risk prediction recall of 81.9%, reduces collision rate to 3.52%, and lowers L2 error to 1.98 m on the DeepAccident-CCoT dataset.

- [DeepSight: Long-Horizon World Modeling via Latent States Prediction for End-to-End Autonomous Driving](https://arxiv.org/abs/2605.10564)
  - Lingjun Zhang, Changjie Wu, Linzhe Shi, Jiangyang Li, Jiaxin Liu, Lei Yang, Hang Zhang, Mu Xu, Hong Wang
  - Publish Date: 2026.05.11
  - Code: [DeepSight](https://github.com/hotdogcheesewhite/DeepSight)
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - DeepSight proposes a driving world model that performs parallel prediction of latent semantic features in BEV space for consecutive future frames, enabling long-horizon world modeling.
    - It introduces an efficient and adaptive text reasoning mechanism that leverages social knowledge and reasoning to improve driving performance in challenging long-tail scenarios.
    - The approach achieves state-of-the-art results on the closed-loop Bench2drive benchmark.

- [CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving](https://arxiv.org/abs/2605.10426)
  - Minqing Huang, Yujiao Xiang, Zihan Liang, Jiajie Huang, Jingqi Wang, Zhi Xu, Feiyang Tan, Hangning Zhou, Mu Yang, Gong Che
  - Publish Date: 2026.05.11
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - CoWorld-VLA proposes a multi-expert world reasoning framework for autonomous driving, where world representations serve as explicit conditions to guide action planning.
    - It extracts complementary world information through multi-source supervision and encodes it into four types of expert tokens: semantic interaction, geometric structure, dynamic evolution, and ego trajectory tokens.
    - A diffusion-based hierarchical multi-expert fusion planner is employed to generate continuous ego trajectories, achieving competitive results on the NAVSIM benchmark.

- [Temporal Sampling Frequency Matters: A Capacity-Aware Study of End-to-End Driving Trajectory Prediction](https://arxiv.org/abs/2605.10388)
  - Yumao Liu, Tao Liu, Xiangyu Li, Jiaxiang Li, Ke Ma
  - Publish Date: 2026.05.11
  - Task: Prediction
  - Datasets: [Waymo](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Investigates temporal sampling frequency as an explicit training design variable for end-to-end driving trajectory prediction, challenging the default use of highest available frequency.
    - Demonstrates model-dependent frequency responses: smaller models benefit from lower or intermediate frequencies, while a larger VLA-style model achieves best performance at the highest frequency across three datasets.
    - Provides capacity-aware analysis showing that sparse sampling may miss cues while dense sampling adds redundant visual content, and that iteration-matched controls rule out unequal training updates as the sole explanation.

- [DriveFuture: Future-Aware Latent World Models for Autonomous Driving](https://arxiv.org/abs/2605.09701)
  - Yufeng Hong, Xiaotian Zhou, Yingyan Li, Xiangpo Zhou, Lin Liu, Yadan Luo, Shaoqing Xu, Lei Yang, Ziying Song
  - Publish Date: 2026.05.10
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveFuture explicitly conditions current latent state modeling on future world states to learn planning-oriented foresight.
    - It uses cross-attention to refine predicted future latent states and a diffusion-based trajectory planner, achieving state-of-the-art performance on NAVSIM benchmarks.

- [VECTOR-Drive: Tightly Coupled Vision-Language and Trajectory Expert Routing for End-to-End Autonomous Driving](https://arxiv.org/abs/2605.08830)
  - Rui Zhao, Jianlin Yu, Zhenhai Gao, Jiaqiao Liu, Fei Gao
  - Publish Date: 2026.05.09
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes VECTOR-DRIVE, a tightly coupled vision-language-action (VLA) framework that keeps all tokens coupled via shared self-attention and routes feed-forward computation by token semantics, coupling vision-language reasoning and trajectory prediction.
    - Achieves 88.91 Driving Score on Bench2Drive, outperforming representative end-to-end and VLA-based baselines, and validates the benefits of shared attention, semantic-aware expert routing, progressive training, and flow-based action decoding.

- [GEM: Generating LiDAR World Model via Deformable Mamba](https://arxiv.org/abs/2605.07326v1)
  - Yang Wu, Zhaojiang Liu, Qiang Meng, Youquan Liu, Renliang Weng, Jianjun Qian, Jian Yang, Jin Xie
  - Publish Date: 2026.05.08
  - Code: [GitHub](https://github.com/wuyang98/GEM)
  - Task: Generation
  - Summary：
    - Proposes GEM, a generative LiDAR world model using deformable Mamba architecture for improved fidelity and imagination.
    - Introduces a LiDAR scene tokenizer and dynamic-static separator for unsupervised disentanglement of features.
    - Achieves state-of-the-art performance on diverse benchmarks, with optional integration for autonomous rollout and what-if scenarios.

- [See Tomorrow, Act Today: Foresight-Driven Autonomous Driving](https://arxiv.org/abs/2605.07195)
  - Bozhou Zhang, Nan Song, Yuang Wang, Jiankang Deng, Xiatian Zhu, Li Zhang
  - Publish Date: 2026.05.08
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - ForeSight introduces a foresight-driven planning framework for autonomous driving, using a world model to generate future scenes before planning actions.
    - The framework shifts from reactive to anticipatory decision-making by conditioning actions on imagined future observations.
    - Experiments on NAVSIM and nuScenes demonstrate state-of-the-art performance compared to previous reactive methods.

- [Information Coordination as a Bridge: A Neuro-Symbolic Architecture for Reliable Autonomous Driving Scene Understanding](https://arxiv.org/abs/2605.04475)
  - Shuo Liu, Lei Shi, Haowen Liu, Jing Xu, Yufei Gao, Yucheng Shi
  - Publish Date: 2026.05.06
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Waymo](https://waymo.com/open/)
  - Summary：
    - Proposes InfoCoordiBridge, a BEV-centric neuro-symbolic architecture that inserts an explicit coordination bridge between perception and language reasoning for reliable autonomous driving scene understanding.
    - Comprises three modules: a unified multi-agent perception layer, an ICA module for aligning and fusing multi-source outputs into a single SceneSummary, and an SSRE module for SceneSummary-grounded reasoning with verification.
    - Experiments on nuScenes and Waymo show that ICA improves fusion consistency and reduces redundancy, while SSRE reduces hallucinated entity mentions compared to VLM and agentic baselines.

- [HERMES++: Toward a Unified Driving World Model for 3D Scene Understanding and Generation](https://arxiv.org/abs/2604.28196)
  - Xin Zhou, Dingkang Liang, Xiwu Chen, Feiyang Tan, Dingyuan Zhang, Hengshuang Zhao, Xiang Bai
  - Publish Date: 2026.04.30
  - Code: [HERMESV2](https://github.com/H-EmbodVis/HERMESV2)
  - Task: Generation
  - Summary：
    - HERMES++ is a unified driving world model that integrates 3D scene understanding and future geometry prediction within a single framework.
    - It utilizes BEV representation, LLM-enhanced world queries, a Current-to-Future Link, and Joint Geometric Optimization to achieve strong performance.
    - The model outperforms specialist approaches in both future point cloud prediction and 3D scene understanding tasks.

- [GSDrive: Reinforcing Driving Policies by Multi-mode Trajectory Probing with 3D Gaussian Splatting Environment](https://arxiv.org/abs/2604.28111)
  - Ziang Guo, Min Chen, Xuefeng Zhang, Yixiao Zhou, Zufeng Zhang, Dzmitry Tsetserukou
  - Publish Date: 2026.04.30
  - Code: [GSDrive](https://github.com/ZionGo6/GSDrive)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - GSDrive exploits 3D Gaussian Splatting for differentiable, physics-based reward shaping in end-to-end driving policy improvement.
    - It incorporates a flow matching-based trajectory predictor for multi-mode trajectory probing, providing immediate dense feedback instead of sparse catastrophic events.

- [Understanding Adversarial Transferability in Vision-Language Models for Autonomous Driving: A Cross-Architecture Analysis](https://arxiv.org/abs/2604.27414)
  - David Fernandez, Pedram MohajerAnsari, Amir Salarpour, Mert D. Pese
  - Publish Date: 2026.04.30
  - Task: Planning
  - Summary：
    - Systematic cross-architecture study of adversarial transferability in VLM-based autonomous driving.
    - Evaluates three representative architectures (Dolphins, OmniDrive, LeapVAD) using physically realizable adversarial patches.
    - Demonstrates high transferability rates (73-91%) and sustained frame-level manipulation over critical decision windows.

- [Judge, Then Drive: A Critic-Centric Vision Language Action Framework for Autonomous Driving](https://arxiv.org/abs/2604.27366)
  - Lijin Yang, Jianing Huang, Zhongzhan Huang, Shu Liu, Hao Yang
  - Publish Date: 2026.04.30
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes CriticVLA, a two-stage framework that first generates a rough trajectory and then refines it using a VLA-based critic, enhancing driving quality.
    - Constructs a large-scale synthetic dataset of 12.9 million annotated trajectories to improve the critic's reasoning and refinement abilities.
    - Achieves state-of-the-art performance on Bench2Drive with a 73.33% total success rate, showing about 30% improvement in challenging scenarios.

- [ProDrive: Proactive Planning for Autonomous Driving via Ego-Environment Co-Evolution](https://arxiv.org/abs/2604.25329)
  - Chuyao Fu, Shengzhe Gan, Zhuoli Ouyang, Yuhan Rui, Xiaowei Chi, Sirui Han, Jiankun Wang, Hong Zhang
  - Publish Date: 2026.04.28
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ProDrive proposes a world-model-based proactive planning framework that enables ego-environment co-evolution for autonomous driving.
    - It jointly trains a query-centric trajectory planner and a bird's-eye-view world model end-to-end, allowing future outcome assessment to directly shape planning.
    - Experiments on NAVSIM v1 show ProDrive outperforms strong baselines in both safety and planning efficiency.

- [Towards Lawful Autonomous Driving: Deriving Scenario-Aware Driving Requirements from Traffic Laws and Regulations](https://arxiv.org/abs/2604.24562)
  - Bowen Jian, Rongjie Yu, Hong Wang, Liqiang Wang, Zihang Zou
  - Publish Date: 2026.04.27
  - Task: Reasoning
  - Summary：
    - Proposes a pipeline that grounds LLM reasoning in a traffic scenario taxonomy through node-wise anchors, improving law-scenario matching by 29.1%.
    - Demonstrates real-world applicability by constructing a law-compliance layer for AV navigation and an onboard compliance monitor.

- [Cross-Stage Coherence in Hierarchical Driving VQA: Explicit Baselines and Learned Gated Context Projectors](https://arxiv.org/abs/2604.22560)
  - Gautam Kumar Jain, Carsten Markgraf, Julian Stähler
  - Publish Date: 2026.04.24
  - Task: VQA
  - Summary：
    - Proposes two complementary mechanisms for cross-stage context passing in hierarchical driving VQA: explicit prompt-based conditioning (training-free) and implicit gated context projectors (training-efficient, ~0.5% parameters).
    - The explicit variant reduces NLI contradiction by up to 42.6% on a domain-adapted 4B VLM, while the implicit variant achieves 34% reduction in planning-stage contradiction and 50% increase in cross-stage entailment on an 8B VLM.
    - Planning language quality improves (CIDEr +30.3%) but lexical overlap degrades due to absence of driving-domain pretraining, highlighting the need for domain adaptation.

- [Frozen LLMs as Map-Aware Spatio-Temporal Reasoners for Vehicle Trajectory Prediction](https://arxiv.org/abs/2604.21479)
  - Yanjiao Liu, Jiawei Liu, Xun Gong, Zifei Nie
  - Publish Date: 2026.04.23
  - Task: Prediction
  - Summary：
    - Introduces a framework using frozen LLMs as reasoning engines for vehicle trajectory prediction, incorporating both dynamic traffic agent features and static map semantics.
    - Employs a traffic encoder and a lightweight CNN to extract scene-level and map features, then transforms them into LLM-compatible tokens via a reprogramming adapter.
    - Achieves strong generalizability across diverse LLM architectures with minimal adaptation, enabling quantitative analysis of map semantics' impact on prediction accuracy.

- [Reasoning About Traversability: Language-Guided Off-Road 3D Trajectory Planning](https://arxiv.org/abs/2604.21249)
  - Byounggun Park, Soonmin Hwang
  - Publish Date: 2026.04.23
  - Task: Planning
  - Summary：
    - Proposes a language refinement framework that restructures annotations into action-aligned pairs, enabling a VLM to generate refined scene descriptions and 3D future trajectories from a single image.
    - Introduces a preference optimization strategy with geometry-aware hard negatives that penalizes trajectories inconsistent with local elevation, along with off-road-specific metrics for traversability and elevation consistency.
    - Experiments on the ORAD-3D benchmark show reductions in average trajectory error and elevation inconsistency, and improvements in traversability compliance.

- [SpanVLA: Efficient Action Bridging and Learning from Negative-Recovery Samples for Vision-Language-Action Model](https://arxiv.org/abs/2604.19710)
  - Zewei Zhou, Ruining Yang, Xuewei, Qi, Yiluan Guo, Sherry X. Chen, Tao Feng, Kateryna Pistunova, Yishan Shen, Lili Su, Jiaqi Ma
  - Publish Date: 2026.04.21
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - SpanVLA integrates an autoregressive reasoning and a flow-matching action expert, introducing an efficient bridge to leverage VLM guidance for planning future trajectories, reducing inference time.
    - Proposes a GRPO-based post-training method that enables learning from positive samples, avoiding negative behaviors, and learning recovery behaviors.
    - Introduces mReasoning, a real-world driving reasoning dataset focused on complex scenarios and negative-recovery samples, with competitive performance on NAVSIM.

- [ST-Prune: Training-Free Spatio-Temporal Token Pruning for Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2604.19145)
  - Lin Sha, Haiyun Guo, Tao Wang, Cong Zhang, Min Huang, Jinqiao Wang, Qinghai Miao
  - Publisher: Chinese Academy of Sciences
  - Publish Date: 2026.04.21
  - Task: Perception
  - Summary：
    - ST-Prune is a training-free, plug-and-play framework for spatio-temporal token pruning in Vision-Language Models (VLMs) for autonomous driving.
    - It consists of Motion-aware Temporal Pruning (MTP) and Ring-view Spatial Pruning (RSP) to exploit redundancies in multi-view, multi-frame inputs.
    - At 90% token reduction, ST-Prune achieves near-lossless performance with inference speeds comparable to existing pruning methods.

- [OneVL: One-Step Latent Reasoning and Planning with Vision-Language Explanation](https://arxiv.org/abs/2604.18486)
  - Jinghui Lu, Jiayi Guan, Zhijian Huang, Jinlong Li, Guang Li, Lingdong Kong, Yingyan Li, Han Wang, Shaoqing Xu, Yuechen Luo, Fang Li, Chenxu Dang, Junli Wang, Tao Xu, Jing Wu, Jianhua Wu, Xiaoshuai Hao, Wen Zhang, Tianyi Jiang, Lingfeng Zhang, Lei Zhou, Yingbo Tang, Jie Wang, Yinfeng Gao, Xizhou Bu, Haochen Tian, Yihang Qiu, Feiyang Jia, Lin Liu, Yigu Ge, Hanbing Li, Yuannan Shen, Jianwei Cui, Hongwei Xie, Bing Wang, Haiyang Sun, Jingwei Zhao, Jiahui Huang, Pei Liu, Zeyu Zhu, Yuncheng Jiang, Zibin Guo, Chuhong Gong, Hanchao Leng, Kun Ma, Naiyang Wang, Guang Chen, Kuiyuan Yang, Hangjun Ye, Long Chen
  - Publisher: Xiaomi
  - Publish Date: 2026.04.20
  - Project Page: [OneVL](https://xiaomi-embodied-intelligence.github.io/OneVL)
  - Task: Planning
  - Summary：
    - OneVL, a unified VLA and World Model framework that routes reasoning through compact latent tokens supervised by dual auxiliary decoders for one-step latent reasoning and planning.
    - It introduces a visual world model decoder that predicts future-frame tokens, forcing the latent space to internalize causal dynamics, achieving state-of-the-art accuracy at answer-only latency.

- [OneDrive: Unified Multi-Paradigm Driving with Vision-Language-Action Models](https://arxiv.org/abs/2604.17915)
  - Yiwei Zhang, Xuesong Chen, Jin Gao, Hanshi Wang, Fudong Ge, Weiming Hu, Shaoshuai Shi, Zhipeng Zhang
  - Publisher: Unknown
  - Publish Date: 2026.04.20
  - Code: [OneDrive](https://github.com/Z1zyw/OneDrive)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org)
  - Summary：
    - OneDrive is a unified autonomous driving framework built upon a pretrained VLM, reconciling heterogeneous decoding behaviors (autoregressive language generation, parallel object detection, trajectory regression) within a single transformer decoder.
    - Trajectory planning is realized in the same causal LLM decoder by introducing structured trajectory queries, enabling planning to share the pretrained attention backbone with images and perception tokens.
    - The model achieves state-of-the-art performance on nuScenes (0.28 L2, 0.18 collision rate) and NAVSIM (86.8 PDMS), with an efficient inference mode reducing latency by approximately 40%.

- [Infrastructure-Centric World Models: Bridging Temporal Depth and Spatial Breadth for Roadside Perception](https://arxiv.org/abs/2604.17651)
  - Siyuan Meng, Chengbo Ai
  - Publisher: Unknown
  - Publish Date: 2026.04.19
  - Task: Perception
  - Summary：
    - Proposes Infrastructure-centric World Models (I-WM) leveraging roadside sensors' bird's-eye, multi-sensor, persistent viewpoint for autonomous driving.
    - Introduces a dual-layer architecture and phased sensor strategy, along with Infrastructure VLA (I-VLA) as a novel unification of roadside perception, language commands, and traffic control actions.

- [Unveiling the Surprising Efficacy of Navigation Understanding in End-to-End Autonomous Driving](https://arxiv.org/abs/2604.12208)
  - Zhihua Hua, Junli Wang, Pengfei LI, Qihao Jin, Bo Zhang, Kehua Sheng, Yilun Chen, Zhongxue Gan, Wenchao Ding
  - Publish Date: 2026.04.14
  - Project Page: [SNG-VLA](https://fudan-magic-lab.github.io/SNG-VLA-web/)
  - Task: Planning
  - Summary：
    - Proposes the Sequential Navigation Guidance (SNG) framework, an efficient representation of global navigation information based on real-world patterns, including navigation paths and turn-by-turn information.
    - Introduces the SNG-QA dataset, a visual question answering dataset based on SNG to align global and local planning.
    - Presents the SNG-VLA model that fuses local and global planning, achieving state-of-the-art performance through precise navigation modeling without auxiliary perception losses.

- [SignReasoner: Compositional Reasoning for Complex Traffic Sign Understanding via Functional Structure Units](https://arxiv.org/abs/2604.10436)
  - Ruibin Wang, Zhenyu Lin, Xinhai Zhao
  - Publish Date: 2026.04.12
  - Task: Perception
  - Summary：
    - SignReasoner, a novel paradigm that transforms general Vision Language Models (VLMs) into expert traffic sign reasoners via Functional Structure Units (FSUs).
    - Introduces a two-stage VLM post-training pipeline: Iterative Caption-FSU Distillation and FSU-GRPO, using Tree Edit Distance as reward to boost compositional reasoning.

- [Learning Vision-Language-Action World Models for Autonomous Driving](https://arxiv.org/abs/2604.09059)
  - Guoqing Wang, Pin Tang, Xiangxuan Ren, Guodongfang Zhao, Bailan Feng, Chao Ma
  - Publish Date: 2026.04.10
  - Project Page: [VLA-World](https://vlaworld.github.io)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Presents VLA-World, a Vision-Language-Action world model that unifies predictive imagination with reflective reasoning to improve driving foresight and safety.
    - Introduces a three-stage training strategy (pretraining, supervised fine-tuning, reinforcement learning) and the nuScenes-GR-20K dataset for generative reasoning.

- [LMGenDrive: Bridging Multimodal Understanding and Generative World Modeling for End-to-End Driving](https://arxiv.org/abs/2604.08719)
  - Hao Shao, Letian Wang, Yang Zhou, Yuxuan Hu, Zhuofan Zong, Steven L. Waslander, Wei Zhan, Hongsheng Li
  - Publish Date: 2026.04.09
  - Task: End-to-End
  - Summary：
    - LMGenDrive, the first framework that combines LLM-based multimodal understanding with generative world models for end-to-end closed-loop driving, generating both future driving videos and control signals.
    - It features a progressive three-stage training strategy, from vision pretraining to multi-step long-horizon driving, to improve stability and performance, supporting both low-latency online planning and autoregressive offline video generation.

- [CrashSight: A Phase-Aware, Infrastructure-Centric Video Benchmark for Traffic Crash Scene Understanding and Reasoning](https://arxiv.org/abs/2604.08457)
  - Rui Gan, Junyi Ma, Pei Li, Xingyou Yang, Kai Chen, Sikai Chen, Bin Ran
  - Publish Date: 2026.04.09
  - Project Page: [CrashSight](https://mcgrche.github.io/crashsight/)
  - Task: Perception
  - Summary：
    - CrashSight, a large-scale vision-language benchmark for roadway crash understanding using real-world roadside camera data, comprising 250 crash videos with 13K annotated multiple-choice question-answer pairs.
    - The benchmark features a two-tier taxonomy: Tier 1 evaluates visual grounding of scene context and involved parties, while Tier 2 probes higher-level reasoning like crash mechanics, causal attribution, and temporal progression.
    - It benchmarks 8 state-of-the-art VLMs, showing that current models struggle with temporal and causal reasoning in safety-critical scenarios, and provides a standardized evaluation framework for infrastructure-assisted perception in cooperative autonomous driving.

- [Orion-Lite: Distilling LLM Reasoning into Efficient Vision-Only Driving Models](https://arxiv.org/abs/2604.08266)
  - Jing Gu, Niccolò Cavagnero, Gijs Dubbelman
  - Publish Date: 2026.04.09
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Orion-Lite, an efficient vision-only student model that distills reasoning knowledge from a massive Vision-Language-Action (VLA) teacher LLM for autonomous driving.
    - Achieves state-of-the-art performance on the Bench2Drive benchmark with a Driving Score of 80.6, surpassing its teacher model through latent feature distillation and trajectory supervision.
    - Demonstrates the significant untapped potential of vision-only architectures for high-performance reactive planning in complex, interactive closed-loop scenarios.

- [Open-Ended Instruction Realization with LLM-Enabled Multi-Planner Scheduling in Autonomous Vehicles](https://arxiv.org/abs/2604.08031)
  - Jiawei Liu, Xun Gong, Fen Fang, Muli Yang, Bohao Qu, Yunfeng Hu, Hong Chen, Xulei Yang, Qing Guo
  - Publish Date: 2026.04.09
  - Task: Planning
  - Summary：
    - Proposes an instruction-realization framework that uses an LLM to interpret open-ended passenger instructions and schedules multiple MPC-based motion planners to generate control signals.
    - Introduces a decoupled, scheduling-centric design for a transparent decision-making chain and a new benchmark for evaluating open-ended instruction realization in closed-loop autonomous driving.

- [On-Policy Distillation of Language Models for Autonomous Vehicle Motion Planning](https://arxiv.org/abs/2604.07944)
  - Amirhossein Afsharrad, Amirhesam Abedsoltan, Ahmadreza Moradipari, Sanjay Lall
  - Publish Date: 2026.04.09
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Studies knowledge distillation for LLM-based motion planning, transferring capabilities from a large teacher model to a smaller, more deployable student model.
    - Introduces on-policy generalized knowledge distillation (GKD), which trains the student on its own outputs using dense token-level feedback from the teacher.
    - Demonstrates that GKD substantially outperforms a dense-feedback RL baseline and approaches teacher-level performance on nuScenes despite a 5x reduction in model size.

- [How Well Do Vision-Language Models Understand Sequential Driving Scenes? A Sensitivity Study](https://arxiv.org/abs/2604.06750)
  - Roberto Brusnicki, Mattia Piccinini, Johannes Betz
  - Publisher: Technical University of Munich
  - Publish Date: 2026.04.08
  - Project Page: [VENUSS](https://V3NU55.github.io)
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org)
  - Summary：
    - Introduces VENUSS (VLM Evaluation oN Understanding Sequential Scenes), a framework for systematic sensitivity analysis of VLM performance on sequential driving scenes.
    - Evaluates 25+ VLMs across 2,600+ scenarios, revealing top models achieve only 57% accuracy and struggle with understanding vehicle dynamics and temporal relations.
    - Provides the first systematic analysis of how input image configurations affect VLM performance on sequential driving scenes.

- [ICR-Drive: Instruction Counterfactual Robustness for End-to-End Language-Driven Autonomous Driving](https://arxiv.org/abs/2604.05378)
  - Kaiser Hamid, Can Cui, Nade Liang
  - Publish Date: 2026.04.07
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Introduces ICR-Drive, a diagnostic framework for instruction counterfactual robustness in end-to-end language-conditioned autonomous driving.
    - Generates controlled instruction variants across four perturbation families (Paraphrase, Ambiguity, Noise, Misleading) to isolate performance changes due to language.
    - Experiments on LMDrive and BEVDriver reveal substantial performance drops from minor instruction changes, highlighting a reliability gap for safety-critical deployment.

- [The Blind Spot of Adaptation: Quantifying and Mitigating Forgetting in Fine-tuned Driving Models](https://arxiv.org/abs/2604.04857)
  - Runhao Mao, Hanshi Wang, Yixiang Yang, Qianli Ma, Jingmeng Zhou, Zhipeng Zhang
  - Publish Date: 2026.04.06
  - Task: End-to-End
  - Datasets: [FidelityDrivingBench](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces a new large-scale dataset of 180K scenes to benchmark catastrophic forgetting in autonomous driving, revealing significant knowledge degradation in existing methods.
    - Proposes the Drive Expert Adapter (DEA), a novel framework that shifts adaptation from weight space to prompt space to enhance driving-task performance without corrupting foundational model parameters.

- [Multimodal Backdoor Attack on VLMs for Autonomous Driving via Graffiti and Cross-Lingual Triggers](https://arxiv.org/abs/2604.04630)
  - Jiancheng Wang, Lidan Liang, Yong Wang, Zengzhen Su, Haifeng Xia, Yuanting Yan, Wei Wang
  - Publish Date: 2026.04.06
  - Task: Perception
  - Summary：
    - GLA introduces a multimodal backdoor attack for VLMs in autonomous driving, using graffiti-based visual triggers generated via stable diffusion inpainting and cross-language text triggers.
    - The attack achieves a 90% Attack Success Rate with only a 10% poisoning ratio and a 0% False Positive Rate on DriveVLM, while not degrading and even improving performance on clean tasks.

- [DriveVA: Video Action Models are Zero-Shot Drivers](https://link.springer.com/chapter/10.1007/978-3-032-37718-0_19)
  - Mengmeng Liu, Diankun Zhang, Jiuming Liu, Jianfeng Cui, Hongwei Xie, Guang Chen, Hangjun Ye, Michael Ying Yang, Francesco Nex, Hao Cheng **ECCV 2026**
  - Publish Date: 2026.04.05
  - Code: [DriveVA](https://github.com/xiaomi-mlab/DriveVA)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org), [Bench2drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - DriveVA, a novel autonomous driving world model that jointly decodes future visual forecasts and action sequences in a shared latent generative process for tighter alignment between planning and scene evolution.
    - The model inherits rich priors from large-scale video generation models to capture spatiotemporal evolution and employs a DiT-based decoder with a video continuation strategy for long-duration rollout consistency.
    - Demonstrates strong zero-shot and cross-domain generalization, achieving a 90.9 PDM score on NAVSIM and significantly reducing L2 error and collision rates on nuScenes and Bench2drive compared to state-of-the-art planners.

- [Sim2Real-AD: A Modular Sim-to-Real Framework for Deploying VLM-Guided Reinforcement Learning in Real-World Autonomous Driving](https://arxiv.org/abs/2604.03497)
  - Zilin Huang, Zhengyang Wan, Zihao Sheng, Boyue Wang, Junwei You, Yue Leng, Sikai Chen
  - Publish Date: 2026.04.03
  - Project Page: [Sim2Real-AD](https://zilin-huang.github.io/Sim2Real-AD-website/)
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Sim2Real-AD, a modular framework for zero-shot sim-to-real transfer of CARLA-trained VLM-guided RL policies to full-scale vehicles without any real-world RL training data.
    - The framework decomposes the transfer problem into four components: a Geometric Observation Bridge (GOB), a Physics-Aware Action Mapping (PAM), a Two-Phase Progressive Training (TPT) strategy, and a Real-time Deployment Pipeline (RDP).
    - Zero-shot deployment on a full-scale Ford E-Transit achieves high success rates in car-following, obstacle avoidance, and stop-sign interaction scenarios.

- [ExploreVLA: Dense World Modeling and Exploration for End-to-End Autonomous Driving](https://arxiv.org/abs/2604.02714)
  - Zihao Sheng, Xin Ye, Jingru Luo, Sikai Chen, Liu Ren
  - Publish Date: 2026.04.03
  - Project Page: [ExploreVLA](https://zihaosheng.github.io/ExploreVLA/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org)
  - Summary：
    - Proposes a unified understanding-and-generation framework for end-to-end autonomous driving that leverages world modeling for exploration and dense supervision.
    - Augments trajectory prediction with future RGB and depth image generation to learn fine-grained visual and geometric representations for planning.
    - Uses the world model's prediction uncertainty as an intrinsic reward for safety-gated policy exploration, optimized via Group Relative Policy Optimization (GRPO).

- [UniDriveVLA: Unifying Understanding, Perception, and Action Planning for Autonomous Driving](https://arxiv.org/abs/2604.02190)
  - Yongkang Li, Lijun Zhou, Sixu Yan, Bencheng Liao, Tianyi Yan, Kaixin Xiong, Long Chen, Hongwei Xie, Bing Wang, Guang Chen, Hangjun Ye, Wenyu Liu, Haiyang Sun, Xinggang Wang
  - Publisher: Xiaomi Research
  - Publish Date: 2026.04.02
  - Project Page: [UniDriveVLA](https://xiaomi-research.github.io/unidrivevla/)
  - Code: [UniDriveVLA](https://github.com/xiaomi-research/unidrivevla)
  - Task: Perception, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - UniDriveVLA, a Unified Driving Vision-Language-Action model based on Mixture-of-Transformers that decouples experts for driving understanding, scene perception, and action planning to overcome the perception-reasoning conflict.
    - It employs a sparse perception paradigm and a three-stage progressive training strategy to enhance spatial perception while preserving the semantic reasoning capability of VLMs.
    - The model achieves state-of-the-art performance in open-loop (nuScenes) and closed-loop (Bench2Drive) evaluations and demonstrates strong performance across perception, prediction, and understanding tasks.

- [Causal Scene Narration with Runtime Safety Supervision for Vision-Language-Action Driving](https://arxiv.org/abs/2604.01723)
  - Yun Li, Yidu Zhang, Simon Thompson, Ehsan Javanmardi, Manabu Tsukada
  - Publish Date: 2026.04.02
  - Task: Perception
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Introduces Causal Scene Narration (CSN), a method to restructure VLA text inputs through intent-constraint alignment, quantitative grounding, and structured separation at inference time with zero GPU cost.
    - Complements CSN with Simplex-based runtime safety supervision and training-time alignment via Plackett-Luce DPO with NLL regularization.
    - Multi-town CARLA evaluation shows CSN improves Driving Score by +31.1% on original LMDrive, with causal structure accounting for 39.1% of the gain, and confirms robustness to realistic sensing errors.

- [DLWM: Dual Latent World Models enable Holistic Gaussian-centric Pre-training in Autonomous Driving](https://arxiv.org/abs/2604.00969)
  - Yiyao Zhu, Ying Xue, Haiming Zhang, Guangfeng Jiang, Wending Zhou, Xu Yan, Jiantao Gao, Yingjie Cai, Bingbing Liu, Zhen Li, Shaojie Shen
  - Publisher: The Chinese University of Hong Kong, Shanghai Jiao Tong University, Shanghai AI Laboratory
  - Publish Date: 2026.04.01
  - Task: Perception, Prediction, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces DLWM, a novel paradigm with Dual Latent World Models designed for holistic gaussian-centric pre-training in autonomous driving using a two-stage approach.
    - In the first stage, predicts 3D Gaussians by self-supervised reconstruction of multi-view semantic and depth images. In the second stage, trains two separate latent world models for temporal feature learning.
    - Demonstrates significant performance gains across Gaussian-centric 3D occupancy perception, 4D occupancy forecasting, and motion planning tasks on SurroundOcc and nuScenes benchmarks.

- [DVGT-2: Vision-Geometry-Action Model for Autonomous Driving at Scale](https://arxiv.org/abs/2604.00813)
  - Sicheng Zuo, Zixun Xie, Wenzhao Zheng, Shaoqing Xu, Fang Li, Hanbing Li, Long Chen, Zhi-Xin Yang, Jiwen Lu
  - Publish Date: 2026.04.01
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes DVGT-2, a streaming Driving Visual Geometry Transformer for online dense 3D geometry reconstruction and trajectory planning, using temporal causal attention and feature caching.
    - Introduces a Vision-Geometry-Action (VGA) paradigm as an alternative to Vision-Language-Action, arguing dense 3D geometry is the critical cue for driving decision-making.
    - The model supports efficient on-the-fly inference with a sliding-window streaming strategy and generalizes across diverse camera configurations without fine-tuning.

- [Bench2Drive-VL: Benchmarks for Closed-Loop Autonomous Driving with Vision-Language Models](https://arxiv.org/abs/2604.01259)
  - Xiaosong Jia, Yuqian Shao, Zhenjie Yang, Qifeng Li, Zhiyuan Zhang, Junchi Yan
  - Publish Date: 2026.04.01
  - Task: Evaluation
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Bench2Drive-VL, a benchmark extending Bench2Drive to bring closed-loop evaluation to Vision-Language Model (VLM)-based autonomous driving.
    - Introduces DriveCommenter, a closed-loop generator for diverse, behavior-grounded question-answer pairs, and a unified protocol allowing VLMs to be plugged into the Bench2Drive environment.

- [C-TRAIL: A Commonsense World Framework for Trajectory Planning in Autonomous Driving](https://arxiv.org/abs/2603.29908)
  - Zhihong Cui, Haoran Tang, Tianyi Li, Yushuai Li, Peiyuan Guan, Amir Taherkordi, Tor Skeie
  - Publish Date: 2026.03.31
  - Code: [C-TRAIL](https://github.com/ZhihongCui/CTRAIL)
  - Task: Planning
  - Datasets: [highD](https://www.highd-dataset.com/), [rounD](https://www.round-dataset.com/)
  - Summary：
    - C-TRAIL, a framework for trajectory planning that couples LLM-derived commonsense with a trust mechanism to address the unreliability of LLM outputs in safety-critical applications.
    - The framework operates through a closed-loop Recall, Plan, and Update cycle, using a dual-trust mechanism and trust-weighted commonsense injected into Monte Carlo Tree Search (MCTS).
    - Experiments on simulated and real-world datasets show C-TRAIL outperforms baselines, significantly reducing ADE and FDE while improving success rate.

- [AutoWorld: Scaling Multi-Agent Traffic Simulation with Self-Supervised World Models](https://arxiv.org/abs/2603.28963)
  - Mozhgan Pourkeshavatz, Tianran Liu, Nicholas Rhinehart
  - Publisher: University of California, Berkeley
  - Publish Date: 2026.03.30
  - Project Page: [AutoWorld](https://auto-world.github.io)
  - Code: [AutoWorld](https://github.com/auto-world/autoworld)
  - Task: Prediction
  - Datasets: [WOSAC](https://waymo.com/open/data/motion/)
  - Summary：
    - AutoWorld, a traffic simulation framework that learns a world model from unlabeled LiDAR occupancy data to improve multi-agent motion generation.
    - The method uses a cascaded Determinantal Point Process to guide sampling for diversity and a motion-aware latent supervision objective to enhance scene dynamics representation.
    - Experiments show AutoWorld achieves state-of-the-art realism on the WOSAC benchmark and demonstrates improved performance with increased unlabeled data, enabling scalable simulation without additional labeling.

- [A Semantic Observer Layer for Autonomous Vehicles: Pre-Deployment Feasibility Study of VLMs for Low-Latency Anomaly Detection](https://arxiv.org/abs/2603.28888)
  - Kunal Runwal, Swaraj Gajare, Daniel Adejumo, Omkar Ankalkope, Siddhant Baroth, Aliasghar Arab
  - Publish Date: 2026.03.30
  - Task: Perception
  - Summary：
    - Proposes a semantic observer layer: a quantized vision-language model (VLM) running alongside the primary AV control loop to monitor for semantic edge cases and trigger fail-safe handoffs.
    - Achieves ~500 ms inference, a ~50x speedup over an unoptimized baseline, by using Nvidia Cosmos-Reason1-7B with NVFP4 quantization and FlashAttention2.
    - Benchmarks accuracy, latency, and quantization behavior, identifying NF4 recall collapse as a hard deployment constraint and mapping performance metrics to safety goals.

- [OccSim: Multi-kilometer Simulation with Long-horizon Occupancy World Models](https://arxiv.org/abs/2603.28887)
  - Tianran Liu, Shengwen Zhao, Mozhgan Pourkeshavarz, Weican Li, Nicholas Rhinehart
  - Publisher: University of California, Berkeley
  - Publish Date: 2026.03.30
  - Task: Generation
  - Summary：
    - OccSim, the first occupancy world model-driven 3D simulator, which can generate over 3,000 continuous frames (over 4 kilometers) from a single initial frame and future ego-actions, an >80x improvement in stable generation length.
    - Powered by a W-DiT based static occupancy world model and a Layout Generator, enabling the synthesis of massive, diverse simulation streams without reliance on pre-recorded logs or HD maps.
    - Data from OccSim can pre-train 4D semantic occupancy forecasting models, achieving up to 74% zero-shot performance on unseen data, outperforming previous asset-based simulators by 22.1%.

- [$AutoDrive\text{-}P^3$: Unified Chain of Perception-Prediction-Planning Thought via Reinforcement Fine-Tuning](https://arxiv.org/abs/2603.28116)
  - Yuqi Ye, Zijian Zhang, Junhong Lin, Shangkun Sun, Changhao Peng, Wei Gao
  - Publish Date: 2026.03.30
  - Code: [$AutoDrive\text{-}P^3$](https://github.com/haha-yuki-haha/AutoDrive-P3)
  - Task: Perception, Prediction, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes $AutoDrive\text{-}P^3$, a novel framework integrating Perception, Prediction, and Planning via structured reasoning to address the lack of synergy in current VLM-based autonomous driving approaches.
    - Introduces the $P^3\text{-}CoT$ dataset for coherent reasoning and the $P^3\text{-}GRPO$ hierarchical reinforcement learning algorithm for progressive supervision across all three tasks.
    - Features dual thinking modes (detailed and fast) to balance inference efficiency with performance, achieving state-of-the-art results on nuScenes and NAVSIM benchmarks.

- [Uni-World VLA: Interleaved World Modeling and Planning for Autonomous Driving](https://arxiv.org/abs/2603.27287)
  - Qiqi Liu, Huan Xu, Jingyu Li, Bin Sun, Zhihui Hao, Dangen She, Xiatian Zhu, Li Zhang
  - Publish Date: 2026.03.28
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Uni-World VLA, a unified vision-language-action (VLA) model that tightly interleaves future frame prediction and trajectory planning in a step-by-step, closed-loop manner.
    - The model alternates between predicting future frames and ego actions, enabling planning decisions to be continuously conditioned on imagined future observations for more adaptive decision-making.
    - Incorporates monocular depth information into frames to provide stronger geometric cues, improving long-horizon scene prediction and achieving competitive performance on the NAVSIM benchmark.

- [Vega: Learning to Drive with Natural Language Instructions](https://arxiv.org/abs/2603.25741)
  - Sicheng Zuo, Yuxuan Li, Wenzhao Zheng, Zheng Zhu, Jie Zhou, Jiwen Lu
  - Publish Date: 2026.03.26
  - Task: Planning
  - Summary：
    - Vega, a unified Vision-Language-World-Action model for instruction-based generation and planning in autonomous driving, employing autoregressive and diffusion paradigms.
    - Constructs a large-scale driving dataset (InstructScene) with around 100,000 scenes annotated with diverse driving instructions and corresponding trajectories.
    - Demonstrates superior planning performance and strong instruction-following abilities, enabling more intelligent and personalized driving systems.

- [Drive My Way: Preference Alignment of Vision-Language-Action Model for Personalized Driving](https://arxiv.org/abs/2603.25740)
  - Zehao Wang, Huaide Jiang, Shuaiwu Dong, Yuping Wang, Hang Qiu, Jiachen Li
  - Publish Date: 2026.03.26
  - Project Page: [Drive My Way](https://dmw-cvpr.github.io/)
  - Code: [Drive My Way](https://github.com/tasl-lab/DMW)
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Drive My Way (DMW), a personalized Vision-Language-Action (VLA) driving framework that aligns with users' long-term driving habits and adapts to real-time user instructions.
    - DMW learns a user embedding from a personalized driving dataset and conditions the policy on this embedding for planning, with natural language instructions providing short-term guidance.
    - Evaluation on Bench2Drive shows improved style instruction adaptation, and user studies confirm its generated behaviors are recognizable as each driver's own style.

- [ETA-VLA: Efficient Token Adaptation via Temporal Fusion and Intra-LLM Sparsification for Vision-Language-Action Models](https://arxiv.org/abs/2603.25766)
  - Yiru Wang, Anqing Jiang, Shuo Wang, Yuwen Heng, Zichong Gu, Hao Sun
  - Publish Date: 2026.03.26
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes ETA-VLA, an Efficient Token Adaptation framework for Vision-Language-Action (VLA) models in autonomous driving to reduce the computational burden of processing historical multi-view frames.
    - Introduces an Intra-LLM Sparse Aggregator (ILSA) that dynamically prunes redundant visual tokens using a text-guided scoring and diversity-preserving strategy, inspired by human driver attention.
    - Achieves comparable performance to SOTA on NAVSIM v2 while reducing FLOPs by ~32%, pruning 85% of visual tokens and cutting inference FLOPs by 61% while retaining 94% accuracy.

- [Learning Rollout from Sampling:An R1-Style Tokenized Traffic Simulation Model](https://arxiv.org/abs/2603.24989)
  - Ziyan Wang, Peng Chen, Ding Li, Chiwei Li, Qichao Zhang, Zhongpu Xia, Guizhen Yu
  - Publish Date: 2026.03.26
  - Task: Generation
  - Datasets: [Waymo Sim Agent](https://waymo.com/open/)
  - Summary：
    - R1Sim, a novel tokenized traffic simulation policy, explores reinforcement learning based on motion token entropy patterns for learning diverse and high-fidelity traffic simulations.
    - Introduces an entropy-guided adaptive sampling mechanism to focus on high-uncertainty, high-potential motion tokens previously overlooked.
    - Optimizes motion behaviors using Group Relative Policy Optimization (GRPO) with a safety-aware reward design, achieving realistic, safe, and diverse multi-agent behaviors.

- [TIGFlow-GRPO: Trajectory Forecasting via Interaction-Aware Flow Matching and Reward-Driven Optimization](https://arxiv.org/abs/2603.24936)
  - Xuepeng Jing, Wenhuan Lu, Hao Meng, Zhizhi Yu, Jianguo Wei
  - Publish Date: 2026.03.26
  - Task: Prediction
  - Summary：
    - TIGFlow-GRPO, a two-stage generative framework for human trajectory forecasting that aligns flow-based generation with behavioral rules.
    - The first stage uses a CFM-based predictor with a Trajectory-Interaction-Graph (TIG) module to model fine-grained visual-spatial interactions.
    - The second stage employs Flow-GRPO post-training, reformulating deterministic flow rollout as stochastic ODE-to-SDE sampling for exploration and optimizing with a composite reward for social compliance and physical feasibility.

- [DreamerAD: Efficient Reinforcement Learning via Latent World Model for Autonomous Driving](https://arxiv.org/abs/2603.24587)
  - Pengxuan Yang, Yupeng Zheng, Deheng Qian, Zebin Xing, Qichao Zhang, Linbo Wang, Yichen Zhang, Shaoyu Guo, Zhongpu Xia, Qiang Chen, Junyu Han, Lingyun Xu, Yifeng Pan, Dongbin Zhao
  - Publish Date: 2026.03.25
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DreamerAD, the first latent world model framework for efficient RL in autonomous driving, compressing diffusion sampling from 100 steps to 1 for an 80x speedup while maintaining visual interpretability.
    - The approach leverages denoised latent features via shortcut forcing for step compression, an autoregressive dense reward model on latent representations, and Gaussian vocabulary sampling for GRPO to constrain exploration to plausible trajectories.
    - Achieves state-of-the-art performance with 87.7 EPDMS on NavSim v2, demonstrating the effectiveness of latent-space RL for autonomous driving.

- [Latent-WAM: Latent World Action Modeling for End-to-End Autonomous Driving](https://arxiv.org/abs/2603.24581)
  - Linbo Wang, Yupeng Zheng, Qiang Chen, Shiwei Li, Yichen Zhang, Zebin Xing, Qichao Zhang, Xiang Li, Deheng Qian, Pengxuan Yang, Yihang Dong, Ce Hao, Xiaoqing Ye, Junyu han, Yifeng Pan, Dongbin Zhao
  - Publish Date: 2026.03.25
  - Task: Prediction, Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Latent-WAM, an efficient end-to-end autonomous driving framework that achieves strong trajectory planning through spatially-aware and dynamics-informed latent world representations.
    - It introduces a Spatial-Aware Compressive World Encoder (SCWE) to distill geometric knowledge and compress multi-view images, and a Dynamic Latent World Model (DLWM) to predict future world states.
    - Achieves state-of-the-art results on NAVSIM v2 and HUGSIM benchmarks with a compact 104M-parameter model, surpassing prior methods with significantly less training data.

- [Toward Physically Consistent Driving Video World Models under Challenging Trajectories](https://arxiv.org/abs/2603.24506)
  - Jiawei Zhou, Zhenxin Zhu, Lingyi Du, Linye Lyu, Lijun Zhou, Zhanqian Wu, Hongcheng Luo, Zhuotao Tian, Bing Wang, Guang Chen, Hangjun Ye, Haiyang Sun, Yu Li
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2026.03.25
  - Project Page: [PhyGenesis](https://wm-research.github.io/PhyGenesis/)
  - Task: Generation
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes PhyGenesis, a world model for generating driving videos with high visual fidelity and strong physical consistency, especially under challenging or counterfactual trajectories.
    - The framework includes a physical condition generator to correct invalid trajectories and a physics-enhanced video generator to produce multi-view driving videos.
    - Trained on a large-scale, physics-rich heterogeneous dataset combining real-world videos and diverse challenging scenarios generated in CARLA, enabling trajectory correction and physically consistent generation.

- [Traffic Sign Recognition in Autonomous Driving: Dataset, Benchmark, and Field Experiment](https://arxiv.org/abs/2603.23034)
  - Guoyang Zhao, Weiqing Qi, Kai Zhang, Chenguang Zhang, Zeying Gong, Zhihai Bi, Kai Chen, Benshan Ma, Ming Liu, Jun Ma
  - Publisher: The Hong Kong University of Science and Technology, Shanghai AI Laboratory
  - Publish Date: 2026.03.24
  - Project Page: [TS-1M](https://guoyangzhao.github.io/projects/ts1m)
  - Task: Perception
  - Datasets: [TS-1M](https://guoyangzhao.github.io/projects/ts1m)
  - Summary：
    - Introduces TS-1M, a large-scale, globally diverse traffic sign dataset with over one million images across 454 categories and a diagnostic benchmark for analyzing model capabilities under practical challenges.
    - Conducts a unified benchmark across three learning paradigms (supervised, self-supervised, multimodal VLMs), revealing semantic alignment as key for generalization and rare-category recognition.
    - Validates practical relevance through real-scene autonomous driving experiments integrating traffic sign recognition with semantic reasoning and spatial localization for map-level decision constraints.

- [KLDrive: Fine-Grained 3D Scene Reasoning for Autonomous Driving based on Knowledge Graph](https://arxiv.org/abs/2603.21029)
  - Ye Tian, Jingyi Zhang, Zihao Wang, Xiaoyuan Ren, Xiaofan Yu, Onat Gungor, Tajana Rosing
  - Publisher: University of California San Diego
  - Publish Date: 2026.03.22
  - Task: VQA
  - Datasets: [NuScenes-QA](https://github.com/qiantianwen/NuScenes-QA)
  - Summary：
    - KLDrive, a knowledge-graph-augmented LLM reasoning framework for fine-grained question answering in autonomous driving, combining an energy-based scene fact construction module with an LLM agent for fact-grounded reasoning.
    - The framework uses structured prompting and few-shot in-context exemplars to adapt to diverse reasoning tasks without heavy task-specific fine-tuning, reducing hallucinations and improving reliability.

- [Understanding Behavior Cloning with Action Quantization](https://arxiv.org/abs/2603.20538)
  - Haoqun Cao, Tengyang Xie
  - Publish Date: 2026.03.20
  - Task: Planning
  - Summary：
    - Provides theoretical foundations for behavior cloning with quantized actions, analyzing error propagation and sample complexity.
    - Shows optimal sample complexity is achievable with log-loss and quantized actions under stable dynamics and policy smoothness.
    - Proposes a model-based augmentation to improve error bounds and establishes fundamental limits for quantization error and statistical complexity.

- [X-World: Controllable Ego-Centric Multi-Camera World Models for Scalable End-to-End Driving](https://arxiv.org/abs/2603.19979)
  - Chaoda Zheng, Sean Li, Jinhao Deng, Zhennan Wang, Shijia Chen, Liqiang Xiao, Ziheng Chi, Hongbin Lin, Kangjie Chen, Boyang Wang, Yu Zhang, Xianming Liu
  - Publish Date: 2026.03.20
  - Task: End-to-End
  - Summary：
    - X-World, an action-conditioned multi-camera generative world model that simulates future video observations for scalable and reproducible evaluation of end-to-end autonomous driving.
    - The model generates future multi-camera video streams from history and action sequences, supporting optional controls over traffic agents, road elements, and appearance (e.g., weather) via text prompts.
    - It features a multi-view latent video generator designed for cross-view geometric consistency and temporal coherence, enabling high-quality, controllable simulation for evaluation and video style transfer.

- [DynFlowDrive: Flow-Based Dynamic World Modeling for Autonomous Driving](https://arxiv.org/abs/2603.19675)
  - Xiaolu Liu, Yicong Li, Song Wang, Junbo Chen, Angela Yao, Jianke Zhu
  - Publish Date: 2026.03.20
  - Code: [DynFlowDrive](https://github.com/xiaolul2/DynFlowDrive)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DynFlowDrive, a latent world model that leverages flow-based dynamics to model the transition of world states under different driving actions.
    - Introduces a stability-aware multi-mode trajectory selection strategy that evaluates candidate trajectories based on the stability of induced scene transitions.
    - Demonstrates consistent improvements on nuScenes and NavSim benchmarks without introducing additional inference overhead.

- [DriveTok: 3D Driving Scene Tokenization for Unified Multi-View Reconstruction and Understanding](https://arxiv.org/abs/2603.19219)
  - Dong Zhuo, Wenzhao Zheng, Sicheng Zuo, Siming Yan, Lu Hou, Jie Zhou, Jiwen Lu
  - Publish Date: 2026.03.19
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - DriveTok, an efficient 3D driving scene tokenizer for unified multi-view reconstruction and understanding, designed to address inefficiency and inconsistency in multi-view driving scenes.
    - It transforms semantically rich visual features into scene tokens using 3D deformable cross-attention and employs a multi-view transformer for reconstruction of RGB, depth, and semantics, with an added 3D head for semantic occupancy prediction.

- [DriveVLM-RL: Neuroscience-Inspired Reinforcement Learning with Vision-Language Models for Safe and Deployable Autonomous Driving](https://arxiv.org/abs/2603.18315)
  - Zilin Huang, Zihao Sheng, Zhengyang Wan, Yansong Qu, Junwei You, Sicong Jiang, Sikai Chen
  - Publish Date: 2026.03.18
  - Project Page: [DriveVLM-RL](https://zilin-huang.github.io/DriveVLM-RL-website/)
  - Code: [DriveVLM-RL](https://zilin-huang.github.io/DriveVLM-RL-website/)
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes DriveVLM-RL, a neuroscience-inspired framework integrating Vision-Language Models (VLMs) into Reinforcement Learning (RL) via a dual-pathway architecture for safe, deployable autonomous driving.
    - Features a Static Pathway for continuous spatial safety assessment and a Dynamic Pathway for attention-gated multi-frame semantic risk reasoning, with a hierarchical reward synthesis mechanism.
    - Employs an asynchronous training pipeline to decouple expensive VLM inference from environment interaction, removing all VLM components at deployment to ensure real-time feasibility.

- [VLM-AutoDrive: Post-Training Vision-Language Models for Safety-Critical Autonomous Driving Events](https://arxiv.org/abs/2603.18178)
  - Mohammad Qazim Bhat, Yufan Huang, Niket Agarwal, Hao Wang, Michael Woods, John Kenyon, Tsung-Yi Lin, Xiaodong Yang, Ming-Yu Liu, Kevin Xie
  - Publish Date: 2026.03.18
  - Task: Perception
  - Summary：
    - VLM-AutoDrive, a modular post-training framework for adapting pretrained Vision-Language Models (VLMs) to high-fidelity anomaly detection in driving.
    - The framework integrates metadata captions, LLM descriptions, VQA pairs, and chain-of-thought reasoning for domain-aligned, interpretable learning.
    - It significantly improves Collision F1 from 0.00 to 0.69 and overall accuracy from 35.35% to 77.27% on real-world dashcam videos.

- [VectorWorld: Efficient Streaming World Model via Diffusion Flow on Vector Graphs](https://arxiv.org/abs/2603.17652)
  - Chaokang Jiang, Desen Zhou, Jiuming Liu, Kevin Li Sun
  - Publish Date: 2026.03.18
  - Code: [VectorWorld](https://github.com/jiangchaokang/VectorWorld)
  - Task: Prediction, Generation
  - Datasets: [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/), [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - VectorWorld, a streaming world model for autonomous driving that generates ego-centric lane-agent vector-graph tiles incrementally during rollout to enable closed-loop evaluation.
    - It addresses key issues in generative world models: history-conditioned initialization via a motion-aware gated VAE, real-time outpainting via a one-step masked completion model, and long-horizon stability via a physics-aligned NPC policy called $Δ$Sim.

- [DriveFix: Spatio-Temporally Coherent Driving Scene Restoration](https://arxiv.org/abs/2603.16306)
  - Heyu Si, Brandon James Denis, Muyang Sun, Dragos Datcu, Yaoru Li, Xin Jin, Ruiju Fu, Yuliia Tatarinova, Federico Landi, Jie Song, Mingli Song, Qi Guo
  - Publish Date: 2026.03.17
  - Task: Perception
  - Datasets: [Waymo](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/), [PandaSet](https://scale.com/open-datasets/pandaset)
  - Summary：
    - DriveFix, a novel multi-view restoration framework that ensures spatio-temporal coherence for driving scenes using an interleaved diffusion transformer architecture.
    - The approach explicitly models temporal dependencies and cross-camera spatial consistency, enforcing restored views to adhere to a unified 3D geometry.
    - Demonstrates state-of-the-art performance in reconstruction and novel view synthesis on Waymo, nuScenes, and PandaSet datasets.

- [Safety Case Patterns for VLA-based driving systems: Insights from SimLingo](https://arxiv.org/abs/2603.16013)
  - Gerhard Yu, Fuyuki Ishikawa, Oluwafemi Odu, Alvine Boaye Belle
  - Publish Date: 2026.03.16
  - Task: End-to-End
  - Summary：
    - Proposes RAISE, a novel safety case design approach for Vision-Language-Action (VLA)-based driving systems, introducing tailored patterns and an extension of Hazard Analysis and Risk Assessment (HARA).
    - Addresses new safety hazards arising from the integration of open-ended natural language inputs into the multimodal control loop of autonomous driving systems.
    - Illustrates the approach with a case study on SimLingo to construct rigorous, evidence-based safety claims for this emerging class of systems.

- [CorrectionPlanner: Self-Correction Planner with Reinforcement Learning in Autonomous Driving](https://arxiv.org/abs/2603.15771)
  - Yihong Guo, Dongqiangzi Ye, Sijia Chen, Anqi Liu, Xianming Liu
  - Publish Date: 2026.03.16
  - Task: Planning
  - Datasets: [Waymax](https://github.com/waymo-research/waymax), [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - CorrectionPlanner, an autoregressive planner with self-correction that models planning as motion-token generation within a propose, evaluate, and correct loop.
    - The method uses a learned collision critic to predict unsafe actions and retains a self-correction trace of unsafe motion tokens to condition the generation of safe actions.
    - Trained with imitation learning followed by model-based reinforcement learning using rollouts from a pretrained world model, it reduces collision rates and achieves state-of-the-art planning scores.

- [CRASH: Cognitive Reasoning Agent for Safety Hazards in Autonomous Driving](https://arxiv.org/abs/2603.15364)
  - Erick Silva, Rehana Yasmin, Ali Shoker
  - Publisher: (Inferred from context: University of Minho, University of Aveiro)
  - Publish Date: 2026.03.16
  - Task: Reasoning
  - Summary：
    - Introduces CRASH, an LLM-based agent that automates reasoning over real-world AV incident reports from the NHTSA database to generate summaries, attribute primary causes, and assess AV contribution.
    - Analysis of 2,168 incidents shows 64% attributed to perception or planning failures and ~50% involve rear-end collisions, highlighting persistent challenges.
    - Validated with domain experts, achieving 86% accuracy in attributing AV system failures, demonstrating potential as a scalable, interpretable tool for automated crash analysis.

- [Learning from Mistakes: Post-Training for Driving VLA with Takeover Data](https://arxiv.org/abs/2603.14972)
  - Yinfeng Gao, Deqing Liu, Qichao Zhang, Yupeng Zheng, Haochen Tian, Guang Li, Hangjun Ye, Long Chen, Da-Wei Ding, Dongbin Zhao
  - Publish Date: 2026.03.16
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://github.com/OpenDriveLab/Bench2Drive)
  - Summary：
    - Proposes TakeVLA, a novel Vision-Language-Action (VLA) post-training framework that uses takeover data to mitigate distribution shift in end-to-end autonomous driving.
    - Introduces pre-takeover language supervision to teach the model proactively about error-prone situations, cultivating a precautionary mindset and enlarging safety margins.
    - Proposes Scenario Dreaming, a reinforcement fine-tuning paradigm that operates in reconstructed takeover scenarios to encourage active exploration beyond passive preference fitting.

- [Bridging Scene Generation and Planning: Driving with World Model via Unifying Vision and Motion Representation](https://arxiv.org/abs/2603.14948)
  - Xingtai Gui, Meijie Zhang, Tianyi Yan, Wencheng Han, Jiahao Gong, Feiyang Tan, Cheng-zhong Xu, Jianbing Shen
  - Publish Date: 2026.03.16
  - Task: Planning, Generation
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - WorldDrive, a holistic framework that couples scene generation and real-time planning via unifying vision and motion representation.
    - Introduces a Trajectory-aware Driving World Model to enforce consistency between visual dynamics and motion intentions, enabling diverse future scene generation.
    - Proposes a Future-aware Rewarder to distill future latent representation from the frozen world model for real-time trajectory evaluation and selection.

- [PerlAD: Towards Enhanced Closed-loop End-to-end Autonomous Driving with Pseudo-simulation-based Reinforcement Learning](https://arxiv.org/abs/2603.14908)
  - Yinfeng Gao, Qichao Zhang, Deqing Liu, Zhongpu Xia, Guang Li, Kun Ma, Guang Chen, Hangjun Ye, Long Chen, Da-Wei Ding, Dongbin Zhao
  - Publish Date: 2026.03.16
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://bench2drive.github.io/), [DOS](https://github.com/opendilab/DOS)
  - Summary：
    - Proposes PerlAD, a novel Pseudo-simulation-based RL method for closed-loop end-to-end autonomous driving that operates in vector space for efficient, rendering-free training.
    - Introduces a prediction world model to generate reactive agent trajectories and a hierarchical decoupled planner combining IL for lateral path generation and RL for longitudinal speed optimization.
    - Achieves state-of-the-art performance on the Bench2Drive benchmark and demonstrates reliability in safety-critical occlusion scenarios on the DOS benchmark.

- [AutoMoT: A Unified Vision-Language-Action Model with Asynchronous Mixture-of-Transformers for End-to-End Autonomous Driving](https://arxiv.org/abs/2603.14851)
  - Wenhui Huang, Songyan Zhang, Qihang Huang, Zhidong Wang, Zhiqi Mao, Collister Chua, Zhan Chen, Long Chen, Chen Lv
  - Publish Date: 2026.03.16
  - Project Page: [AutoMoT](https://automot-website.github.io/)
  - Task: End-to-End
  - Summary：
    - Proposes AutoMoT, an end-to-end autonomous driving framework that unifies reasoning and action generation in a single vision-language-action model.
    - Leverages a mixture-of-transformer architecture with joint attention sharing and asynchronous fast-slow inference for efficient policy generation.
    - Investigates the functional boundary of pre-trained VLMs in AD, finding semantic prompting sufficient for scene understanding but fine-tuning essential for action-level tasks like planning.

- [WorldVLM: Combining World Model Forecasting and Vision-Language Reasoning](https://arxiv.org/abs/2603.14497)
  - Stefan Englmeier, Katharina Winter, Fabian B. Flohr
  - Publisher: Technical University of Munich
  - Publish Date: 2026.03.15
  - Task: Planning, Prediction
  - Summary：
    - Proposes WorldVLM, a hybrid architecture that unifies Vision-Language Models (VLMs) for high-level contextual reasoning and World Models (WMs) for accurate future scene dynamics prediction in autonomous driving.
    - The VLM generates interpretable behavior commands to guide the driving WM, enabling context-aware actions and addressing the complementary strengths of decision-making and environmental forecasting.

- [Risk-Controllable Multi-View Diffusion for Driving Scenario Generation](https://arxiv.org/abs/2603.11534)
  - Hongyi Lin, Wenxiu Shi, Heye Huang, Dingyi Zhuang, Song Zhang, Yang Liu, Xiaobo Qu, Jinhua Zhao
  - Publish Date: 2026.03.12
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes RiskMV-DPO, a pipeline for physically-informed, risk-controllable multi-view driving scenario generation to synthesize diverse long-tail, high-stakes situations.
    - Introduces a geometry-appearance alignment module and a region-aware direct preference optimization (RA-DPO) strategy to ensure spatial-temporal coherence and geometric fidelity in generated scenes.
    - Demonstrates state-of-the-art performance on nuScenes, improving 3D detection mAP and reducing FID, shifting world models from passive prediction to proactive, controllable synthesis.

- [DriveXQA: Cross-modal Visual Question Answering for Adverse Driving Scene Understanding](https://arxiv.org/abs/2603.11380)
  - Mingzhe Tao, Ruiping Liu, Junwei Zheng, Yufan Chen, Kedi Ying, M. Saquib Sarfraz, Kailun Yang, Jiaming Zhang, Rainer Stiefelhagen
  - Publish Date: 2026.03.11
  - Task: VQA
  - Summary：
    - Proposes DriveXQA, a multimodal dataset for autonomous driving VQA with 102,505 QA pairs across three levels (global scene, allocentric, ego-vehicle centric), four visual modalities, and various sensor failure cases and weather conditions.
    - Introduces MVX-LLM, a token-efficient architecture with a Dual Cross-Attention (DCA) projector to fuse multiple complementary visual modalities, showing improved performance in challenging conditions like fog.

- [DynVLA: Learning World Dynamics for Action Reasoning in Autonomous Driving](https://arxiv.org/abs/2603.11041)
  - Shuyao Shang, Bing Zhan, Yunfei Yan, Yuqi Wang, Yingyan Li, Yasong An, Xiaoman Wang, Jierui Liu, Lu Hou, Lue Fan, Zhaoxiang Zhang, Tieniu Tan
  - Publisher: Chinese Academy of Sciences, Institute of Automation
  - Publish Date: 2026.03.11
  - Task: Planning, Reasoning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [Bench2Drive](https://bench2drive.github.io/)
  - Summary：
    - DynVLA, a driving Vision-Language-Action (VLA) model, introduces a new Chain-of-Thought (CoT) paradigm termed Dynamics CoT, which forecasts compact world dynamics before action generation for more informed and physically grounded decision-making.
    - The model introduces a Dynamics Tokenizer to compress future evolution into a small set of dynamics tokens and decouples ego-centric and environment-centric dynamics for more accurate world modeling in interaction-intensive scenarios.
    - DynVLA is trained to generate dynamics tokens before actions via Supervised Fine-Tuning (SFT) and Reinforcement Fine-Tuning (RFT), improving decision quality while maintaining latency-efficient inference, and outperforms Textual CoT and Visual CoT methods across multiple benchmarks.

- [RESBev: Making BEV Perception More Robust](https://arxiv.org/abs/2603.09529)
  - Lifeng Zhuo, Kefan Jin, Zhe Liu, Hesheng Wang
  - Publish Date: 2026.03.10
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes RESBev, a resilient and plug-and-play BEV perception method to enhance robustness against sensor degradation and adversarial attacks.
    - Reframes perception robustness as a latent semantic prediction problem, using a latent world model to learn BEV state transitions and predict clean features.
    - Operates at the semantic feature level of the Lift-Splat-Shoot pipeline, enabling recovery that generalizes across disturbances without modifying the backbone.

- [Probing the Reliability of Driving VLMs: From Inconsistent Responses to Grounded Temporal Reasoning](https://arxiv.org/abs/2603.09512)
  - Chun-Peng Chang, Chen-Yu Wang, Holger Caesar, Alain Pagani
  - Publish Date: 2026.03.10
  - Task: Reasoning
  - Summary：
    - Investigates the reliability of Vision-Language Models (VLMs) as driving assistants, focusing on challenges of response inconsistency and limited temporal reasoning.
    - Introduces FutureVQA, a human-annotated benchmark dataset for assessing future scene reasoning in driving contexts.
    - Proposes a self-supervised tuning approach with chain-of-thought reasoning to improve model consistency and temporal reasoning without requiring temporal labels.

- [StyleVLA: Driving Style-Aware Vision Language Action Model for Autonomous Driving](https://arxiv.org/abs/2603.09482)
  - Yuan Gao, Dengyuan Hua, Mattia Piccinini, Finn Rasmus Schäfer, Korbinian Moller, Lin Li, Johannes Betz
  - Publisher: Technical University of Munich
  - Publish Date: 2026.03.10
  - Task: Perception, Planning
  - Summary：
    - StyleVLA, a physics-informed Vision Language Action (VLA) framework for generating diverse and physically plausible driving behaviors adapted to specific styles (e.g., sporty, comfortable).
    - Introduces a hybrid loss combining a kinematic consistency constraint with a continuous regression head to improve trajectory feasibility.
    - Trained on a large-scale instruction dataset with over 1.2k scenarios and 118k samples, built upon Qwen3-VL-4B, and outperforms proprietary and state-of-the-art models on a composite driving score.

- [Comparative Analysis of Patch Attack on VLM-Based Autonomous Driving Architectures](https://arxiv.org/abs/2603.08897)
  - David Fernandez, Pedram MohajerAnsari, Amir Salarpour, Long Cheng, Abolfazl Razi, Mert D. Pesé
  - Publish Date: 2026.03.09
  - Task: Perception
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Presents a systematic framework for comparative adversarial evaluation across three VLM architectures for autonomous driving: Dolphins, OmniDrive (Omni-L), and LeapVAD.
    - Evaluates physically realizable patch attacks using black-box optimization with semantic homogenization in CARLA simulation, revealing severe vulnerabilities and sustained multi-frame failures.
    - Analysis exposes distinct architectural vulnerability patterns, demonstrating that current VLM designs inadequately address adversarial threats in safety-critical applications.

- [SAMoE-VLA: A Scene Adaptive Mixture-of-Experts Vision-Language-Action Model for Autonomous Driving](https://arxiv.org/abs/2603.08113)
  - Zihan You, Hongwei Liu, Chenxu Dang, Zhe Wang, Sining Ang, Aoqi Wang, Yan Wang
  - Publish Date: 2026.03.09
  - Task: Perception, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - SAMoE-VLA, a scene-adaptive Vision-Language-Action framework that conditions expert selection on structured scene representations (BEV features) instead of token embeddings for stable autonomous driving.
    - Introduces a Conditional Cross-Modal Causal Attention mechanism to integrate world state, linguistic intent, and action history into a unified causal reasoning process.
    - Achieves state-of-the-art performance on nuScenes and LangAuto benchmarks, outperforming prior VLA-based and world-model-based approaches with fewer parameters.

- [NaviDriveVLM: Decoupling High-Level Reasoning and Motion Planning for Autonomous Driving](https://arxiv.org/abs/2603.07901)
  - Ximeng Tao, Pardis Taghavi, Dimitar Filev, Reza Langari, Gaurav Pandey
  - Publisher: Texas A&M University
  - Publish Date: 2026.03.09
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - NaviDriveVLM, a decoupled framework for autonomous driving that separates high-level reasoning from motion planning using a large-scale Navigator and a lightweight trainable Driver.
    - This design preserves strong reasoning ability while reducing training cost and provides an explicit, interpretable intermediate representation for downstream planning.
    - Experiments on the nuScenes benchmark show NaviDriveVLM outperforms large VLM baselines in end-to-end motion planning.

- [Kinematics-Aware Latent World Models for Data-Efficient Autonomous Driving](https://arxiv.org/abs/2603.07264)
  - Jiazhuo Li, Linjiang Cao, Qi Liu, Xi Xiong
  - Publish Date: 2026.03.07
  - Task: Perception
  - Summary：
    - Proposes a kinematics-aware latent world model framework for autonomous driving, building upon the Recurrent State-Space Model (RSSM) to incorporate vehicle kinematic information and geometry-aware supervision.
    - The structured latent dynamics improve long-horizon imagination fidelity and stabilize policy optimization, demonstrating gains in sample efficiency and driving performance over model-free and pixel-based world-model baselines.

- [Perception-Aware Multimodal Spatial Reasoning from Monocular Images](https://arxiv.org/abs/2603.06985)
  - Yanchun Cheng, Rundong Wang, Xulei Yang, Alok Prakash, Daniela Rus, Marcelo H Ang, ShiJie Li
  - Publisher: Massachusetts Institute of Technology
  - Publish Date: 2026.03.07
  - Task: Perception
  - Summary：
    - Proposes a perception-aware multimodal reasoning framework that equips Vision-Language Models (VLMs) with explicit object-centric grounding using Visual Reference Tokens (VRTs) for joint visual-textual reasoning.
    - Introduces a Multimodal Chain-of-Thought (MM-CoT) dataset and a deterministic ordering strategy to supervise unordered VRT sets, enabling effective training via standard supervised fine-tuning.
    - Achieves substantial improvements on the SURDS benchmark for spatial reasoning in monocular driving scenarios, outperforming prior methods including RL-based approaches.

- [BEVLM: Distilling Semantic Knowledge from LLMs into Bird's-Eye View Representations](https://arxiv.org/abs/2603.06576)
  - Thomas Monninger, Shaoyuan Xie, Qi Alfred Chen, Sihao Ding
  - Publish Date: 2026.03.06
  - Task: Perception
  - Summary：
    - BEVLM, a framework connecting spatially consistent, semantically distilled Bird's-Eye View (BEV) representations with Large Language Models (LLMs) for autonomous driving.
    - The method enables more effective LLM reasoning in cross-view driving scenes, improving accuracy by 46% by using BEV features as unified inputs.
    - Distilling semantic knowledge from LLMs into BEV representations significantly improves closed-loop end-to-end driving performance by 29% in safety-critical scenarios.

- [NOVA: Next-step Open-Vocabulary Autoregression for 3D Multi-Object Tracking in Autonomous Driving](https://arxiv.org/abs/2603.06254)
  - Kai Luo, Xu Wang, Rui Fan, Kailun Yang
  - Publish Date: 2026.03.06
  - Code: [NOVA](https://github.com/xifen523/NOVA)
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/), [KITTI](http://www.cvlibs.net/datasets/kitti/)
  - Summary：
    - NOVA, a novel paradigm for 3D Multi-Object Tracking that shifts from traditional distance-based matching to generative spatio-temporal semantic modeling using autoregressive Large Language Models.
    - It reformulates 3D trajectories as structured spatio-temporal semantic sequences, enabling simultaneous encoding of physical motion continuity and deep linguistic priors for identity consistency.
    - Achieves significant performance gains on novel categories, with a 20.21% absolute improvement in AMOTA on nuScenes, using a compact 0.5B parameter model.

- [K-Gen: A Multimodal Language-Conditioned Approach for Interpretable Keypoint-Guided Trajectory Generation](https://arxiv.org/abs/2603.04868)
  - Mingxuan Mu, Guo Yang, Lei Chen, Ping Wu, Jianxun Cui
  - Publish Date: 2026.03.05
  - Task: Planning
  - Datasets: [WOMD](https://waymo.com/open/data/motion/), [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - K-Gen, an interpretable keypoint-guided multimodal framework that leverages MLLMs to unify rasterized BEV map inputs with textual scene descriptions for trajectory generation.
    - Instead of directly predicting full trajectories, K-Gen generates interpretable keypoints along with reasoning that reflects agent intentions, which are refined into accurate trajectories.
    - The method applies T-DAPO, a trajectory-aware reinforcement fine-tuning algorithm, to enhance keypoint generation, outperforming baselines on WOMD and nuPlan.

- [PRAM-R: A Perception-Reasoning-Action-Memory Framework with LLM-Guided Modality Routing for Adaptive Autonomous Driving](https://arxiv.org/abs/2603.04222)
  - Yi Zhang, Xian Zhang, Saisi Zhao, Yinglei Song, Chengdong Wu, Nenad Petrovic, Alois Knoll
  - Publisher: Technical University of Munich
  - Publish Date: 2026.03.04
  - Task: Perception, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - PRAM-R, a unified Perception-Reasoning-Action-Memory framework with LLM-Guided Modality Routing for adaptive autonomous driving, featuring an asynchronous dual-loop design.
    - The framework uses an LLM router to select and weight modalities based on environmental context and sensor diagnostics, paired with a hierarchical memory module for temporal consistency.
    - Evaluation shows an 87.2% reduction in routing oscillations via hysteresis-based stabilization and a 6.22% modality reduction while maintaining trajectory accuracy comparable to full-modality baselines on nuScenes.

- [Real-Time Generative Policy via Langevin-Guided Flow Matching for Autonomous Driving](https://arxiv.org/abs/2603.02613)
  - Tianze Zhu, Yinuo Wang, Wenjun Zou, Tianyi Zhang, Likun Wang, Letian Tao, Feihong Zhang, Yao Lyu, Shengbo Eben Li
  - Publish Date: 2026.03.03
  - Task: Planning
  - Datasets: [DeepMind Control Suite](https://github.com/deepmind/dm_control)
  - Summary：
    - Proposes DACER-F, a diffusion actor-critic method using flow matching for online RL, enabling single-step inference for real-time decision-making in autonomous driving.
    - Introduces a method that leverages Langevin dynamics and Q-function gradients to dynamically optimize actions toward a target distribution balancing high Q-value and exploration.
    - Demonstrates superior performance in complex driving simulations and scalability on the DeepMind Control Suite, achieving high scores with ultra-low inference latency.

- [VLMFusionOcc3D: VLM Assisted Multi-Modal 3D Semantic Occupancy Prediction](https://arxiv.org/abs/2603.02609)
  - A. Enes Doruk, Hasan F. Ates
  - Publish Date: 2026.03.03
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/), [SemanticKITTI](http://www.semantic-kitti.org/)
  - Summary：
    - VLMFusionOcc3D, a robust multimodal framework for dense 3D semantic occupancy prediction, leveraging Vision-Language Models (VLMs) to anchor ambiguous voxel features to stable semantic concepts.
    - Introduces Instance-driven VLM Attention (InstVLM) to inject high-level semantic priors into 3D voxels and Weather-Aware Adaptive Fusion (WeathFusion) to dynamically re-weight sensor contributions based on environmental reliability.
    - Employs a Depth-Aware Geometric Alignment (DAGA) loss for structural consistency and demonstrates performance improvements on state-of-the-art baselines, especially in challenging weather scenarios.

- [AnchorDrive: LLM Scenario Rollout with Anchor-Guided Diffusion Regeneration for Safety-Critical Scenario Generation](https://arxiv.org/abs/2603.02542)
  - Zhulin Jiang, Zetao Li, Cheng Wang, Ziwen Wang, Chen Xiong
  - Publish Date: 2026.03.03
  - Task: Generation
  - Datasets: [highD](https://www.highd-dataset.com/)
  - Summary：
    - AnchorDrive, a two-stage safety-critical scenario generation framework combining an LLM for controllable generation and a diffusion model for realistic trajectory regeneration.
    - The first stage uses an LLM driver agent with a plan assessor for semantically controllable scenario generation under natural language constraints.
    - The second stage extracts anchor points from LLM trajectories to guide a diffusion model, regenerating trajectories with improved realism while preserving user intent.

- [LLM-MLFFN: Multi-Level Autonomous Driving Behavior Feature Fusion via Large Language Model](https://arxiv.org/abs/2603.02528)
  - Xiangyu Li, Tianyi Wang, Xi Cheng, Rakesh Chowdary Machineni, Zhaomiao Guo, Sikai Chen, Junfeng Jiao, Christian Claudel
  - Publish Date: 2026.03.03
  - Task: Perception
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary：
    - LLM-MLFFN, a novel LLM-enhanced multi-level feature fusion network for autonomous driving behavior classification, integrating priors from large-scale pre-trained models.
    - The framework comprises a multi-level feature extraction module, a semantic description module using LLMs, and a dual-channel feature fusion network with weighted attention.
    - Evaluation on the Waymo dataset shows superior performance, achieving over 94% classification accuracy and demonstrating the value of combining structured feature modeling with semantic abstraction.

- [LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving](https://arxiv.org/abs/2603.01928)
  - Yuechen Luo, Fang Li, Shaoqing Xu, Yang Ji, Zehan Zhang, Bing Wang, Yuannan Shen, Jianwei Cui, Long Chen, Guang Chen, Hangjun Ye, Zhi-Xin Yang, Fuxi Wen
  - Publish Date: 2026.03.02
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - LaST-VLA, a framework shifting reasoning from discrete symbolic processing to a physically grounded Latent Spatio-Temporal Chain-of-Thought to address semantic-perceptual decoupling in Vision-Language-Action models.
    - Implements a dual-feature alignment mechanism to distill geometric constraints from 3D foundation models and dynamic foresight from world models into the latent space.
    - Employs a progressive SFT training strategy and GRPO reinforcement learning, setting new records on NAVSIM benchmarks and excelling in spatial-temporal reasoning.

- [Unifying Language-Action Understanding and Generation for Autonomous Driving](https://arxiv.org/abs/2603.01441)
  - Xinyang Wang, Qian Liu, Wenjie Ding, Zhao Yang, Wei Li, Chang Liu, Bailin Li, Kun Zhan, Xianpeng Lang, Wei Chen
  - Publish Date: 2026.03.02
  - Task: End-to-End, Generation
  - Summary：
    - Introduces LinkVLA, a novel Vision-Language-Action (VLA) architecture for autonomous driving that unifies language and action tokens into a shared discrete codebook to enforce cross-modal consistency.
    - Proposes an auxiliary action understanding objective to create a deep semantic link by training the model to generate captions from trajectories, fostering bidirectional language-action mapping.
    - Replaces auto-regressive generation with a two-step coarse-to-fine (C2F) method, reducing inference time by 86% while improving instruction following accuracy and driving performance in closed-loop benchmarks.

- [Unleashing VLA Potentials in Autonomous Driving via Explicit Learning from Failures](https://arxiv.org/abs/2603.01063)
  - Yuechen Luo, Qimao Chen, Fang Li, Shaoqing Xu, Jaxin Liu, Ziying Song, Zhi-xin Yang, Fuxi Wen
  - Publish Date: 2026.03.01
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes ELF-VLA, a framework that augments RL with structured diagnostic feedback to address performance plateaus in Vision-Language-Action models for autonomous driving.
    - Generates detailed, interpretable failure reports to identify specific failure modes, enabling targeted Feedback-Guided Refinement and improved training.
    - Achieves state-of-the-art performance on the NAVSIM benchmark for PDMS, EPDMS score, and high-level planning accuracy.

- [DriveCode: Domain Specific Numerical Encoding for LLM-Based Autonomous Driving](https://arxiv.org/abs/2603.00919)
  - Zhiye Wang, Yanbo Jiang, Rui Zhou, Bo Zhang, Fang Zhang, Zhenhua Xu, Yaqin Zhang, Jianqiang Wang
  - Publish Date: 2026.03.01
  - Task: End-to-End
  - Summary：
    - Introduces DriveCode, a novel numerical encoding method for LLM-based autonomous driving that represents numbers as dedicated embeddings rather than discrete text tokens to improve numerical reasoning and precision.
    - Employs a number projector to map numbers into the language model's hidden space, enabling seamless integration with visual and textual features in a unified multimodal sequence.
    - Demonstrates superior performance in trajectory prediction and control signal generation on OmniDrive, DriveGPT4, and DriveGPT4-V2 datasets.

- [Wild-Drive: Off-Road Scene Captioning and Path Planning via Robust Multi-modal Routing and Efficient Large Language Model](https://arxiv.org/abs/2603.00694)
  - Zihang Wang, Xu Li, Benwu Wang, Wenkai Zhu, Xieyuanli Chen, Dong Kong, Kailin Lyu, Yinan Du, Yiming Peng, Haoyang Che
  - Publish Date: 2026.02.28
  - Code: [Wild-Drive](https://github.com/wangzihanggg/Wild-Drive)
  - Task: Planning
  - Datasets: [OR-C2P Benchmark](https://github.com/wangzihanggg/Wild-Drive)
  - Summary：
    - Proposes Wild-Drive, an efficient framework for off-road scene captioning and path planning, addressing vulnerability to sensor degradations like rain, fog, and darkness.
    - Introduces MoRo-Former, a task-conditioned modality-routing bridge, to adaptively aggregate reliable multimodal information under degraded sensing conditions.
    - Integrates an efficient LLM with a planning token and GRU decoder to generate structured captions and predict future trajectories, and releases the OR-C2P Benchmark for evaluation.

- [Risk-Aware World Model Predictive Control for Generalizable End-to-End Autonomous Driving](https://arxiv.org/abs/2602.23259)
  - Jiangxin Sun, Feng Xue, Teng Long, Chang Liu, Jian-Fang Hu, Wei-Shi Zheng, Nicu Sebe
  - Publisher: University of Macau, University of Chinese Academy of Sciences, University of Trento
  - Publish Date: 2026.02.26
  - Task: End-to-End
  - Summary：
    - Proposes RaWMPC, a unified framework for end-to-end autonomous driving that addresses generalization via robust control without reliance on expert demonstrations.
    - Leverages a world model to predict consequences of candidate actions and selects low-risk actions through explicit risk evaluation, enhanced by a risk-aware interaction strategy.
    - Introduces a self-evaluation distillation method to distill risk-avoidance capabilities from the world model into a generative action proposal network.

- [MindDriver: Introducing Progressive Multimodal Reasoning for Autonomous Driving](https://arxiv.org/abs/2602.21952)
  - Lingjun Zhang, Yujian Yuan, Changjie Wu, Xinyuan Chang, Xin Cai, Shuang Zeng, Linzhe Shi, Sijin Wang, Hang Zhang, Mu Xu
  - Publish Date: 2026.02.25
  - Code: [MindDriver](https://github.com/hotdogcheesewhite/MindDriver)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes MindDriver, a progressive multimodal reasoning framework for autonomous driving that enables VLM to imitate human-like progressive thinking through semantic understanding, imagination, and trajectory planning.
    - Develops a feedback-guided automatic data annotation pipeline to generate aligned multimodal reasoning training data and a progressive reinforcement fine-tuning method for optimization.

- [NoRD: A Data-Efficient Vision-Language-Action Model that Drives without Reasoning](https://arxiv.org/abs/2602.21172)
  - Ishaan Rawal, Shubh Gupta, Yihan Hu, Wei Zhan
  - Publish Date: 2026.02.24
  - Project Page: [NoRD](https://nord-vla-ai.github.io/)
  - Task: End-to-End
  - Datasets: [Waymo](https://waymo.com/open/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes NoRD, a Vision-Language-Action model for autonomous driving that achieves competitive performance while being fine-tuned on <60% of the data and requiring no reasoning annotations.
    - Identifies and overcomes difficulty bias in standard GRPO for small, reasoning-free datasets by incorporating the Dr. GRPO algorithm to mitigate high-variance rollouts.

- [VGGDrive: Empowering Vision-Language Models with Cross-View Geometric Grounding for Autonomous Driving](https://arxiv.org/abs/2602.20794)
  - Jie Wang, Guang Li, Zhijian Huang, Chenxu Dang, Hangjun Ye, Yahong Han, Long Chen
  - Publisher: (Inferred from authors/context)
  - Publish Date: 2026.02.24
  - Task: Perception, Planning
  - Summary：
    - Proposes VGGDrive, a novel architecture that empowers Vision-Language Models (VLMs) with cross-view geometric grounding for autonomous driving by bridging 3D geometric features from frozen 3D models.
    - Introduces a plug-and-play Cross-View 3D Geometric Enabler (CVGE) that decouples the base VLM and injects 3D features through a hierarchical adaptive mechanism.
    - Demonstrates enhanced performance across five autonomous driving benchmarks, including cross-view risk perception, motion prediction, and trajectory planning tasks.

- [Efficient and Explainable End-to-End Autonomous Driving via Masked Vision-Language-Action Diffusion](https://arxiv.org/abs/2602.20577)
  - Jiaru Zhang, Manav Gagvani, Can Cui, Juntong Peng, Ruqi Zhang, Ziran Wang
  - Publish Date: 2026.02.24
  - Task: Perception, Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes MVLAD-AD, a masked vision-language-action diffusion framework for autonomous driving that bridges efficient planning and semantic explainability.
    - Introduces a discrete action tokenization strategy to create a compact codebook of kinematically feasible waypoints from real-world driving distributions.
    - Employs geometry-aware embedding learning and an action-priority decoding strategy to improve planning precision and provide high-fidelity, explainable reasoning.

- [MeanFuser: Fast One-Step Multi-Modal Trajectory Generation and Adaptive Reconstruction via MeanFlow for End-to-End Autonomous Driving](https://arxiv.org/abs/2602.20060)
  - Junli Wang, Xueyi Liu, Yinan Zheng, Zebing Xing, Pengfei Li, Guang Li, Kun Ma, Guang Chen, Hangjun Ye, Zhongpu Xia, Long Chen, Qichao Zhang
  - Publish Date: 2026.02.23
  - Code: [MeanFuser](https://github.com/wjl2244/MeanFuser)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - MeanFuser, an end-to-end autonomous driving method that enhances efficiency and robustness by introducing Gaussian Mixture Noise (GMN) to guide generative sampling, enabling a continuous representation of the trajectory space.
    - It adapts "MeanFlow Identity" to end-to-end planning, modeling the mean velocity field to eliminate numerical errors from ODE solvers and significantly accelerate inference.
    - It designs a lightweight Adaptive Reconstruction Module (ARM) that enables the model to implicitly select from sampled proposals or reconstruct a new trajectory via attention weights.

- [Safe and Interpretable Multimodal Path Planning for Multi-Agent Cooperation](https://arxiv.org/abs/2602.19304)
  - Haojun Shi, Suyu Ye, Katherine M. Guerrerio, Jianzhi Shen, Yifan Yin, Daniel Khashabi, Chien-Ming Huang, Tianmin Shu
  - Publish Date: 2026.02.22
  - Task: Planning
  - Summary：
    - CaPE (Code as Path Editor), a safe and interpretable multimodal path planning method for multi-agent cooperation, which generates and updates path plans based on the environment and language communication.
    - The method leverages a vision-language model (VLM) to synthesize a path editing program verified by a model-based planner, grounding communication to safe and interpretable path plan updates.
    - Evaluated in diverse simulated and real-world scenarios including multi-robot and human-robot cooperation in autonomous driving, household, and joint carrying tasks, demonstrating enhanced plan alignment to communication.

- [Open-Vocabulary Domain Generalization in Urban-Scene Segmentation](https://arxiv.org/abs/2602.18853)
  - Dong Zhao, Qi Zang, Nan Pu, Wenjing Li, Nicu Sebe, Zhun Zhong
  - Publisher: University of Trento
  - Publish Date: 2026.02.21
  - Task: Perception
  - Datasets: [Waymo](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/), [KITTI](http://www.cvlibs.net/datasets/kitti/), [BDD100K](https://bdd-data.berkeley.edu/)
  - Summary：
    - Introduces Open-Vocabulary Domain Generalization in Semantic Segmentation (OVDG-SS), a new setting addressing both unseen domains and unseen categories in urban-driving scenarios.
    - Proposes S2-Corr, a state-space-driven text-image correlation refinement mechanism to mitigate domain-induced distortions in pre-trained Vision-Language Models.
    - Establishes the first benchmark for OVDG-SS in autonomous driving, covering synthetic-to-real and real-to-real generalization.

- [OODBench: Out-of-Distribution Benchmark for Large Vision-Language Models](https://arxiv.org/abs/2602.18094)
  - Ling Lin, Yang Bai, Heng Su, Congcong Zhu, Yaoxing Wang, Yang Zhou, Huazhu Fu, Jingrun Chen
  - Publish Date: 2026.02.20
  - Task: Evaluation
  - Datasets: [OODBench](https://arxiv.org/abs/2602.18094)
  - Summary：
    - Proposes OODBench, a predominantly automated method for constructing benchmarks to evaluate Vision-Language Models (VLMs) on out-of-distribution (OOD) data, containing 40K instance-level OOD instance-category pairs.
    - Introduces a reliable automated assessment metric using a Basic-to-Advanced Progression of prompted questions to assess the impact of OOD data on questions of varying difficulty.
    - Summarizes substantial findings and insights to facilitate future research in the acquisition and evaluation of OOD data, showing current VLMs exhibit notable performance degradation on OODBench.

- [Conditional Flow Matching for Continuous Anomaly Detection in Autonomous Driving on a Manifold-Aware Spectral Space](https://arxiv.org/abs/2602.17586)
  - Antonio Guillen-Perez
  - Publish Date: 2026.02.19
  - Task: Perception
  - Datasets: [Waymo Open Motion Dataset](https://waymo.com/open/)
  - Summary：
    - Presents Deep-Flow, an unsupervised safety-critical anomaly detection framework using Optimal Transport Conditional Flow Matching (OT-CFM) to model the probability density of expert driving.
    - Introduces a low-rank spectral manifold via PCA for kinematic smoothness and stable log-likelihood estimation, and an Early Fusion Transformer with goal conditioning for multi-modal junctions.
    - Identifies a predictability gap between kinematic danger and semantic non-compliance, surfacing overlooked out-of-distribution behaviors like lane violations to enable data-driven safety validation.

- [DriveFine: Refining-Augmented Masked Diffusion VLA for Precise and Robust Driving](https://arxiv.org/abs/2602.14577)
  - Chenxu Dang, Sining Ang, Yongkang Li, Haochen Tian, Jie Wang, Guang Li, Hangjun Ye, Jie Ma, Long Chen, Yan Wang
  - Publish Date: 2026.02.16
  - Code: [DriveFine](https://github.com/MSunDYY/DriveFine)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveFine, a masked diffusion Vision-Language-Action (VLA) model combining flexible decoding with self-correction for autonomous driving.
    - Introduces a novel plug-and-play block-MoE design, decoupling a refinement expert from a generation expert to preserve pretrained capabilities and enable explicit expert selection.
    - Employs a hybrid reinforcement learning strategy to encourage effective exploration while maintaining stability, demonstrating strong efficacy and robustness on NAVSIM benchmarks.

- [Self-Supervised JEPA-based World Models for LiDAR Occupancy Completion and Forecasting](https://arxiv.org/abs/2602.12540)
  - Haoran Zhu, Anna Choromanska
  - Publisher: New York University
  - Publish Date: 2026.02.13
  - Task: Prediction
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/)
  - Summary：
    - Proposes AD-LiST-JEPA, a self-supervised world model for autonomous driving that predicts future spatiotemporal evolution from LiDAR data using a Joint-Embedding Predictive Architecture (JEPA).
    - Evaluates the learned representations through a downstream LiDAR-based occupancy completion and forecasting (OCF) task, jointly assessing perception and prediction.
    - Demonstrates improved OCF performance with a pretrained encoder after JEPA-based world model learning, leveraging large volumes of unlabeled data.

- [Talk2DM: Enabling Natural Language Querying and Commonsense Reasoning for Vehicle-Road-Cloud Integrated Dynamic Maps with Large Language Models](https://arxiv.org/abs/2602.11860)
  - Lu Tao, Jinxuan Luo, Yousuke Watanabe, Zhengshu Zhou, Yuhuan Lu, Shen Ying, Pan Zhang, Fei Zhao, Hiroaki Takada
  - Publish Date: 2026.02.12
  - Task: Reasoning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Talk2DM, a plug-and-play module that extends Vehicle-Road-Cloud Dynamic Map (VRC-DM) systems with natural-language-supported querying and commonsense reasoning capabilities.
    - Built upon a novel chain-of-prompt (CoP) mechanism that integrates human-defined rules with the commonsense knowledge of large language models (LLMs).
    - Experiments show Talk2DM can seamlessly switch across different LLMs while maintaining high query accuracy, with practical potential demonstrated by achieving over 93% accuracy with a 2-5 second response time.

- [SToRM: Supervised Token Reduction for Multi-modal LLMs toward efficient end-to-end autonomous driving](https://arxiv.org/abs/2602.11656)
  - Seo Hyun Kim, Jin Bok Park, Do Yeon Koo, Ho Gun Park, Il Yong Chun
  - Publish Date: 2026.02.12
  - Task: End-to-End
  - Summary：
    - Proposes SToRM, the first Supervised Token Reduction framework for multi-modal LLMs to enable efficient End-to-End autonomous driving while maintaining performance comparable to using all visual tokens.
    - The framework uses a lightweight importance predictor, a supervised training approach with pseudo-supervision from an all-token LLM, and an anchor-context merging module to reduce token redundancy.
    - Experiments show SToRM outperforms state-of-the-art E2E driving MLLMs under the same token budget, maintaining performance while reducing computational cost by up to 30x.

- [ResWorld: Temporal Residual World Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2602.10884)
  - Jinqing Zhang, Zehua Fu, Zelin Xu, Wenying Dai, Qingjie Liu, Yunhong Wang
  - Publish Date: 2026.02.11
  - Code: [ResWorld](https://github.com/mengtan00/ResWorld.git)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes Temporal Residual World Model (TR-World) for end-to-end autonomous driving, focusing on dynamic object modeling by calculating temporal residuals of scene representations to extract dynamic information without detection/tracking.
    - Introduces a Future-Guided Trajectory Refinement (FGTR) module that interacts prior trajectories with future BEV features, refining trajectories with future road conditions and providing supervision to prevent world model collapse.
    - Achieves state-of-the-art planning performance on nuScenes and NAVSIM datasets.

- [From Steering to Pedalling: Do Autonomous Driving VLMs Generalize to Cyclist-Assistive Spatial Perception and Planning?](https://arxiv.org/abs/2602.10771)
  - Krishna Kanth Nakka, Vedasri Nakka
  - Publish Date: 2026.02.11
  - Task: VQA, Perception, Planning
  - Summary：
    - Introduces CyclingVQA, a diagnostic benchmark to evaluate Vision-Language Models (VLMs) on cyclist-centric perception, spatio-temporal understanding, and traffic-rule-to-lane reasoning.
    - Evaluates 31+ VLMs, finding current models show encouraging capabilities but have clear gaps in cyclist-specific reasoning, with driving-specialized models often underperforming strong generalist VLMs in this domain.
    - Provides systematic error analysis identifying recurring failure modes to guide the development of more effective cyclist-assistive intelligent systems.

- [HiST-VLA: A Hierarchical Spatio-Temporal Vision-Language-Action Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2602.13329)
  - Yiru Wang, Zichong Gu, Yu Gao, Anqing Jiang, Zhigang Sun, Shuo Wang, Yuwen Heng, Hao Sun
  - Publish Date: 2026.02.11
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes HiST-VLA, a Hierarchical Spatio-Temporal VLA model for reliable trajectory generation, addressing limitations like imprecise numerical reasoning and weak 3D spatial awareness.
    - Integrates geometric awareness, state history prompting, and dynamic token sparsification to enhance reasoning and computational efficiency.
    - Employs a hierarchical transformer-based planner with dynamic latent regularization to refine VLA waypoints, achieving state-of-the-art performance on the NAVSIM v2 benchmark.

- [Found-RL: foundation model-enhanced reinforcement learning for autonomous driving](https://arxiv.org/abs/2602.10458)
  - Yansong Qu, Zihao Sheng, Zilin Huang, Jiancong Chen, Yuhao Luo, Tianyi Wang, Yiheng Feng, Samuel Labi, Sikai Chen
  - Publisher: Purdue University
  - Publish Date: 2026.02.11
  - Code: [Found-RL](https://github.com/ys-qu/found-rl)
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Found-RL, a platform to efficiently enhance RL for autonomous driving using foundation models, featuring an asynchronous batch inference framework to decouple heavy VLM reasoning from the simulation loop.
    - Introduces Value-Margin Regularization (VMR) and Advantage-Weighted Action Guidance (AWAG) to distill VLM action suggestions into the RL policy, and uses a Conditional Contrastive Action Alignment method to address CLIP's dynamic blindness for reward shaping.

- [Adaptive Time Step Flow Matching for Autonomous Driving Motion Planning](https://arxiv.org/abs/2602.10285)
  - Ananya Trivedi, Anjian Li, Mohamed Elnoor, Yusuf Umut Ciftci, Avinash Singh, Jovin D'sa, Sangjae Bae, David Isele, Taskin Padir, Faizan M. Tariq
  - Publisher: Northeastern University
  - Publish Date: 2026.02.10
  - Project Page: [Flow Matching for Self-Driving](https://flow-matching-self-driving.github.io/)
  - Task: Planning
  - Datasets: [Waymo Open Motion Dataset](https://waymo.com/open/)
  - Summary：
    - Proposes a conditional flow matching framework for real-time joint prediction of surrounding agents and ego trajectory planning, using a lightweight variance estimator to adaptively select inference steps online.
    - Introduces a trajectory post-processing step as a convex quadratic program to enhance ride quality with negligible computational overhead.
    - Achieves a 20 Hz update rate, enabling online deployment, and demonstrates improved smoothness and constraint adherence over baseline models on maneuvers like lane changes and unprotected turns.

- [SteerVLA: Steering Vision-Language-Action Models in Long-Tail Driving Scenarios](https://arxiv.org/abs/2602.08440)
  - Tian Gao, Celine Tan, Catherine Glossop, Timothy Gao, Jiankai Sun, Kyle Stachowicz, Shirley Wu, Oier Mees, Dorsa Sadigh, Sergey Levine, Chelsea Finn
  - Publish Date: 2026.02.09
  - Project Page: [SteerVLA](https://steervla.github.io/)
  - Task: Planning
  - Summary：
    - SteerVLA, a method that leverages the reasoning of Vision-Language Models (VLMs) to produce fine-grained language instructions that steer a Vision-Language-Action (VLA) driving policy.
    - Introduces a rich language interface between a high-level VLM and a low-level VLA policy to ground reasoning in control outputs, using a VLM to augment driving data with detailed language annotations.
    - Evaluated on a challenging closed-loop benchmark, outperforming state-of-the-art methods by 4.77 points in overall driving score and by 8.04 points on a long-tail subset.

- [Vision and language: Novel Representations and Artificial intelligence for Driving Scene Safety Assessment and Autonomous Vehicle Planning](https://arxiv.org/abs/2602.07680)
  - Ross Greer, Maitrayee Keskar, Angel Martinez-Sanchez, Parthib Roy, Shashank Shriram, Mohan Trivedi
  - Publish Date: 2026.02.07
  - Task: Planning
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces a lightweight, category-agnostic hazard screening approach using CLIP-based image-text similarity for low-latency semantic hazard detection without explicit object detection.
    - Examines integrating scene-level vision-language embeddings into a transformer-based trajectory planner, finding naive conditioning does not improve accuracy, highlighting the need for task-informed representation extraction.
    - Investigates using natural language as an explicit behavioral constraint on motion planning, showing passenger-style instructions grounded in visual scenes suppress severe planning failures and improve safety in ambiguous scenarios.

- [Seeing Roads Through Words: A Language-Guided Framework for RGB-T Driving Scene Segmentation](https://arxiv.org/abs/2602.07343)
  - Ruturaj Reddy, Hrishav Bakul Barua, Junn Yong Loo, Thanh Thi Nguyen, Ganesh Krishnasamy
  - Publish Date: 2026.02.07
  - Task: Perception
  - Summary：
    - Proposes CLARITY, a framework for RGB-Thermal semantic segmentation that dynamically adapts its fusion strategy based on detected scene conditions using vision-language model (VLM) priors.
    - Introduces mechanisms to preserve valid dark-object semantics often discarded by noise-suppression methods and a hierarchical decoder to enforce structural consistency for sharper object boundaries.
    - Achieves state-of-the-art performance on the MFNet dataset with 62.3% mIoU and 77.5% mAcc.

- [DriveWorld-VLA: Unified Latent-Space World Modeling with Vision-Language-Action for Autonomous Driving](https://arxiv.org/abs/2602.06521)
  - Feiyang jia, Lin Liu, Ziying Song, Caiyan Jia, Hangjun Ye, Xiaoshuai Hao, Long Chen
  - Publish Date: 2026.02.06
  - Code: [DriveWorld-VLA](https://github.com/liulin815/DriveWorld-VLA.git)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - A novel framework that unifies world modeling and planning within a latent space by tightly integrating Vision-Language-Action (VLA) and world models at the representation level.
    - Enables the VLA planner to benefit directly from holistic scene-evolution modeling and assess how candidate actions impact future scene evolution, reducing reliance on dense annotated supervision.
    - Achieves state-of-the-art performance on NAVSIM and nuScenes benchmarks, supporting controllable, action-conditioned imagination at the feature level.

- [ROMAN: Reward-Orchestrated Multi-Head Attention Network for Autonomous Driving System Testing](https://arxiv.org/abs/2602.05629)
  - Jianlei Chi, Yuzhen Wu, Jiaxuan Hou, Xiaodong Zhang, Ming Fan, Suhui Sun, Weijun Dai, Bo Li, Jianguo Sun, Jun Sun
  - Publisher: Baidu
  - Publish Date: 2026.02.05
  - Task: Generation
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - ROMAN, a novel scenario generation approach for ADS testing that combines a multi-head attention network with a traffic law weighting mechanism to generate high-risk violation scenarios.
    - The approach uses an LLM-based risk weighting module to evaluate violations based on severity and occurrence, modeling interactions among vehicles and traffic signals.
    - Evaluated on the Baidu Apollo ADS in CARLA, ROMAN surpassed state-of-the-art tools in violation count and diversity, generating scenarios for every clause of input traffic laws.

- [AppleVLM: End-to-end Autonomous Driving with Advanced Perception and Planning-Enhanced Vision-Language Models](https://arxiv.org/abs/2602.04256)
  - Yuxuan Han, Kunyuan Wu, Qianyi Shao, Renxiang Xiao, Zilu Wang, Cansen Jiang, Yi Xiao, Liang Hu, Yunjiang Lou
  - Publish Date: 2026.02.04
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - AppleVLM, an advanced perception and planning-enhanced VLM model for robust end-to-end driving, addressing challenges like suboptimal lane perception and language biases.
    - Introduces a novel vision encoder using a deformable transformer for multi-view, multi-timestep fusion and a dedicated planning modality encoding Bird's-Eye-View information to mitigate navigation biases.
    - Features a VLM decoder fine-tuned by a hierarchical Chain-of-Thought to integrate vision, language, and planning features, achieving state-of-the-art performance in CARLA and real-world deployment on an AGV.

- [Natural Language Instructions for Scene-Responsive Human-in-the-Loop Motion Planning in Autonomous Driving using Vision-Language-Action Models](https://arxiv.org/abs/2602.04184)
  - Angel Martinez-Sanchez, Parthib Roy, Ross Greer
  - Publisher: Mi3-Lab
  - Publish Date: 2026.02.04
  - Code: [doScenes-VLM-Planning](https://github.com/Mi3-Lab/doScenes-VLM-Planning)
  - Task: Planning
  - Datasets: [doScenes](https://github.com/Mi3-Lab/doScenes-VLM-Planning), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces doScenes, the first real-world dataset linking free-form passenger instructions to nuScenes ground-truth motion for instruction-conditioned planning.
    - Adapts the OpenEMMA end-to-end driving framework to integrate passenger-style language prompts, enabling linguistic conditioning before trajectory generation.
    - Demonstrates that instruction conditioning substantially improves planning robustness, preventing extreme failures and improving trajectory alignment with well-phrased prompts.

- [InstaDrive: Instance-Aware Driving World Models for Realistic and Consistent Video Generation](https://arxiv.org/abs/2602.03242)
  - Zhuoran Yang, Xi Guo, Chenjing Ding, Chiyu Wang, Wei Wu, Yanyong Zhang
  - Publish Date: 2026.02.03
  - Project Page: [InstaDrive](https://shanpoyang654.github.io/InstaDrive/page.html)
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - InstaDrive, a novel framework for generating realistic driving videos, addresses instance-level temporal consistency and spatial geometric fidelity in world models.
    - Introduces an Instance Flow Guider to propagate instance features for temporal consistency and a Spatial Geometric Aligner for precise positioning and occlusion modeling.
    - Achieves state-of-the-art video generation quality and enhances downstream autonomous driving tasks, with procedural simulation in CARLA for safety-critical scenario evaluation.

- [ConsisDrive: Identity-Preserving Driving World Models for Video Generation by Instance Mask](https://arxiv.org/abs/2602.03213)
  - Zhuoran Yang, Yanyong Zhang
  - Publish Date: 2026.02.03
  - Project Page: [ConsisDrive](https://shanpoyang654.github.io/ConsisDrive/page.html)
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces ConsisDrive, an identity-preserving driving world model designed to enforce temporal consistency at the instance level to prevent identity drift in generated videos.
    - Incorporates two key components: Instance-Masked Attention to preserve object identity across frames and Instance-Masked Loss to adaptively emphasize foreground regions.
    - Achieves state-of-the-art driving video generation quality and demonstrates significant improvements in downstream autonomous driving tasks on the nuScenes dataset.

- [LiFlow: Flow Matching for 3D LiDAR Scene Completion](https://arxiv.org/abs/2602.02232)
  - Andrea Matteazzi, Dietmar Tutsch
  - Publisher: University of Parma
  - Publish Date: 2026.02.02
  - Code: [LiFlow](https://github.com/matteandre/LiFlow)
  - Task: Perception
  - Datasets: [KITTI](https://www.cvlibs.net/datasets/kitti/)
  - Summary：
    - Introduces the first flow matching framework for 3D LiDAR scene completion, improving upon diffusion-based methods by ensuring consistent initial distributions between training and inference.
    - Employs a nearest neighbor flow matching loss and a Chamfer distance loss to enhance both local structure and global coverage in the alignment of point clouds.
    - Achieves state-of-the-art performance across multiple metrics for scene completion.

- [UniDriveDreamer: A Single-Stage Multimodal World Model for Autonomous Driving](https://arxiv.org/abs/2602.02002)
  - Guosheng Zhao, Yaozeng Wang, Xiaofeng Wang, Zheng Zhu, Tingdong Yu, Guan Huang, Yongchen Zai, Ji Jiao, Changliang Xue, Xiaole Wang, Zhen Yang, Futang Zhu, Xingang Wang
  - Publish Date: 2026.02.02
  - Task: Prediction, Generation
  - Summary：
    - UniDriveDreamer, a single-stage unified multimodal world model for autonomous driving that directly generates multimodal future observations (multi-camera video and LiDAR sequences) without intermediate representations or cascaded modules.
    - Introduces a LiDAR-specific VAE and a video VAE, with a proposed Unified Latent Anchoring (ULA) method to align their latent distributions for cross-modal compatibility and training stability.
    - Employs a diffusion transformer to jointly model the geometric correspondence and temporal evolution of the aligned, fused features, conditioned by structured scene layout information per modality.

- [UniDWM: Towards a Unified Driving World Model via Multifaceted Representation Learning](https://arxiv.org/abs/2602.01536)
  - Shuai Liu, Siheng Ren, Xiaoyao Zhu, Quanmin Liang, Zefeng Li, Qiang Li, Xin Hu, Kai Huang
  - Publish Date: 2026.02.02
  - Code: [UniDWM](https://github.com/Say2L/UniDWM)
  - Task: Perception, Prediction, Planning, Generation
  - Summary：
    - UniDWM, a unified driving world model that advances autonomous driving through multifaceted representation learning, constructing a structure- and dynamic-aware latent world representation.
    - The model uses a joint reconstruction pathway and a collaborative generation framework with a conditional diffusion transformer to forecast future world evolution.
    - The framework is shown to be a variation of VAE, providing theoretical guidance for multifaceted representation learning, and is effective for trajectory planning, 4D reconstruction and generation.

- [HERMES: A Holistic End-to-End Risk-Aware Multimodal Embodied System with Vision-Language Models for Long-Tail Autonomous Driving](https://arxiv.org/abs/2602.00993)
  - Weizhe Tang, Junwei You, Jiaxi Liu, Zhaoyi Wang, Rui Gan, Zilin Huang, Feng Wei, Bin Ran
  - Publisher: University of Wisconsin-Madison, University of California, Berkeley, Tsinghua University
  - Publish Date: 2026.02.01
  - Task: End-to-End
  - Summary：
    - HERMES, a holistic risk-aware end-to-end multimodal driving framework designed to inject explicit long-tail risk cues into trajectory planning for safe operation in mixed-traffic scenarios.
    - Employs a foundation-model-assisted annotation pipeline to produce structured Long-Tail Scene Context and Long-Tail Planning Context, capturing hazard-centric cues with maneuver intent and safety preference.
    - Introduces a Tri-Modal Driving Module that fuses multi-view perception, historical motion cues, and semantic guidance for risk-aware accurate trajectory planning under long-tail conditions.

- [Drive-JEPA: Video JEPA Meets Multimodal Trajectory Distillation for End-to-End Driving](https://arxiv.org/abs/2601.22032)
  - Linhan Wang, Zichong Yang, Chen Bai, Guoxiang Zhang, Xiaotong Liu, Xiaoyin Zheng, Xiao-Xiao Long, Chang-Tien Lu, Cheng Lu
  - Publish Date: 2026.01.29
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes Drive-JEPA, a framework integrating Video Joint-Embedding Predictive Architecture (V-JEPA) with multimodal trajectory distillation for end-to-end autonomous driving.
    - Adapts V-JEPA to pretrain a ViT encoder on driving videos for predictive representations aligned with planning, and introduces a proposal-centric planner that distills diverse simulator and human trajectories.
    - Achieves state-of-the-art performance on NAVSIM, with the V-JEPA representation outperforming prior methods and the full framework setting new benchmarks.

- [LLM-Driven Scenario-Aware Planning for Autonomous Driving](https://arxiv.org/abs/2601.21876)
  - He Li, Zhaowei Chen, Rui Gao, Guoliang Li, Qi Hao, Shuai Wang, Chengzhong Xu
  - Publish Date: 2026.01.29
  - Task: Planning
  - Summary：
    - Proposes LAP, an LLM-driven adaptive planning method that switches between high-speed and precise driving modes for autonomous vehicles.
    - Achieves this by leveraging an LLM for scene understanding and integrating its inference into a joint optimization of mode configuration and motion planning, solved with tree-search MPC and alternating minimization.
    - Implementation in ROS shows superior performance in simulation compared to benchmarks in terms of driving time and success rate.

- [Drive-KD: Multi-Teacher Distillation for VLMs in Autonomous Driving](https://arxiv.org/abs/2601.21288)
  - Weitong Lian, Zecong Tang, Haoran Li, Tianjian Gao, Yifei Wang, Zixu Wang, Lingyi Meng, Tengju Ru, Zhejun Cui, Yichen Zhu, Hangshuo Cao, Qi Kang, Tianxing Chen, Yusen Qin, Kaixuan Wang, Yu Zhang
  - Publish Date: 2026.01.29
  - Task: Planning
  - Summary：
    - Drive-KD, a framework that decomposes autonomous driving into a "perception-reasoning-planning" triad and transfers these capabilities via knowledge distillation.
    - Introduces layer-specific attention as the distillation signal to construct capability-specific single-teacher models and a multi-teacher framework with asymmetric gradient projection to mitigate gradient conflicts.
    - The distilled InternVL3-1B model achieves better overall performance than the pretrained 78B model on DriveBench and surpasses GPT-5.1 on planning, with significantly reduced GPU memory and higher throughput.

- [ScenePilot-Bench: A Large-Scale Dataset and Benchmark for Evaluation of Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2601.19582)
  - Yujin Wang, Yutong Zheng, Wenxian Fan, Tianyi Wang, Hongqing Chu, Daxin Tian, Bingzhao Gao, Jianqiang Wang, Hong Chen
  - Publish Date: 2026.01.27
  - Task: Evaluation
  - Summary：
    - Introduces ScenePilot-Bench, a large-scale first-person driving benchmark built on the diverse ScenePilot-4K dataset (3,847 hours of driving videos with multi-granularity annotations).
    - Features a four-axis evaluation suite assessing VLM capabilities in scene understanding, spatial perception, motion planning, and GPT-Score, with safety-aware metrics and cross-region generalization settings.
    - Provides empirical analyses benchmarking representative VLMs to clarify performance boundaries and identify gaps for driving-oriented reasoning in safety-critical contexts.

- [AutoDriDM: An Explainable Benchmark for Decision-Making of Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2601.14702)
  - Zecong Tang, Zixu Wang, Yifei Wang, Weitong Lian, Tianjian Gao, Haoran Li, Tengju Ru, Lingyi Meng, Zhejun Cui, Yichen Zhu, Qi Kang, Kaixuan Wang, Yu Zhang
  - Publish Date: 2026.01.21
  - Task: Evaluation
  - Datasets: [AutoDriDM](https://arxiv.org/abs/2601.14702)
  - Summary：
    - AutoDriDM, a decision-centric, progressive benchmark for evaluating Vision-Language Models (VLMs) in autonomous driving, containing 6,650 questions across Object, Scene, and Decision dimensions.
    - The benchmark evaluates mainstream VLMs to delineate the perception-to-decision capability boundary, revealing weak alignment between perception and decision-making performance.
    - It includes explainability analyses of models' reasoning processes, identifying key failure modes, and introduces an analyzer model to automate large-scale annotation.

- [VILTA: A VLM-in-the-Loop Adversary for Enhancing Driving Policy Robustness](https://arxiv.org/abs/2601.12672)
  - Qimao Chen, Fang Li, Shaoqing Xu, Zhiyi Lai, Zixun Xie, Yuechen Luo, Shengyin Jiang, Hanbing Li, Long Chen, Bing Wang, Yi Zhang, Zhi-Xin Yang
  - Publish Date: 2026.01.19
  - Task: Planning
  - Summary：
    - Introduces VILTA (VLM-In-the-Loop Trajectory Adversary), a novel framework that integrates a Vision Language Model (VLM) directly into the closed-loop training of autonomous driving agents.
    - The VLM actively comprehends the dynamic environment and strategically generates challenging, long-tail scenarios by directly editing surrounding agents' future trajectories.
    - This approach leverages the VLM's generalization to create a diverse curriculum of plausible critical scenarios, substantially enhancing the safety and robustness of the resulting driving policy.

- [Generative Scenario Rollouts for End-to-End Autonomous Driving](https://arxiv.org/abs/2601.11475)
  - Rajeev Yasarla, Deepti Hegde, Shizhong Han, Hsin-Pai Cheng, Yunxiao Shi, Meysam Sadeghigooghari, Shweta Mahajan, Apratim Bhattacharyya, Litian Liu, Risheek Garrepalli, Thomas Svantesson, Fatih Porikli, Hong Cai
  - Publisher: Qualcomm AI Research
  - Publish Date: 2026.01.16
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes Generative Scenario Rollouts (GeRo), a plug-and-play framework for Vision-Language-Action (VLA) models that jointly performs planning and generation of language-grounded future traffic scenes via autoregressive rollouts.
    - Employs a rollout-consistency loss to stabilize predictions and preserve text-action alignment, enabling temporally consistent, language-grounded rollouts for long-horizon reasoning and multi-agent planning.
    - Integrates reinforcement learning with generative rollouts, achieving state-of-the-art closed-loop and open-loop performance on Bench2Drive with strong zero-shot robustness.

- [MAD: Motion Appearance Decoupling for efficient Driving World Models](https://arxiv.org/abs/2601.09452)
  - Ahmad Rahimi, Valentin Gerard, Eloi Zablocki, Matthieu Cord, Alexandre Alahi
  - Publisher: EPFL VITA
  - Publish Date: 2026.01.14
  - Project Page: [MAD-World-Model](https://vita-epfl.github.io/MAD-World-Model/)
  - Task: Generation
  - Summary：
    - Proposes an efficient adaptation framework to convert generalist video diffusion models into controllable driving world models by decoupling motion learning from appearance synthesis.
    - Uses a two-stage reasoning-rendering paradigm: first inferring dynamics via skeletonized agent videos, then rendering realistic RGB appearance, achieving state-of-the-art performance with less than 6% of prior compute.

- [Leveraging 3D Representation Alignment and RGB Pretrained Priors for LiDAR Scene Generation](https://arxiv.org/abs/2601.07692)
  - Nicolas Sereyjol-Garros, Ellington Kirby, Victor Besnier, Nermin Samet
  - Publisher: Valeo AI
  - Publish Date: 2026.01.12
  - Project Page: [R3DPA](https://github.com/valeoai/R3DPA)
  - Code: [R3DPA](https://github.com/valeoai/R3DPA)
  - Task: Generation
  - Datasets: [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)
  - Summary：
    - R3DPA, a LiDAR scene generation method that unlocks image-pretrained priors for LiDAR point clouds and leverages self-supervised 3D representations for state-of-the-art results.
    - The method aligns intermediate generative features with self-supervised 3D features to improve quality and transfers knowledge from large-scale image-pretrained models to mitigate limited LiDAR data.
    - Enables point cloud control at inference for tasks like object inpainting and scene mixing using only an unconditional model.

- [Efficient Visual Question Answering Pipeline for Autonomous Driving via Scene Region Compression](https://arxiv.org/abs/2601.07092)
  - Yuliang Cai, Dongqiangzi Ye, Zitian Chen, Chongruo Wu
  - Publish Date: 2026.01.11
  - Task: VQA
  - Summary：
    - Proposes SRC-Pipeline, an efficient VLM framework for autonomous driving VQA that compresses early frame tokens into a small number of high-level tokens while keeping full tokens for recent frames.
    - Achieves a 66% reduction in FLOPs while maintaining comparable performance, enabling more effective real-time operation in safety-critical driving settings.

- [Modular Autonomy with Conversational Interaction: An LLM-driven Framework for Decision Making in Autonomous Driving](https://arxiv.org/abs/2601.05806)
  - Marvin Seegert, Korbinian Moller, Johannes Betz
  - Publisher: Technical University of Munich
  - Publish Date: 2026.01.09
  - Task: Planning
  - Summary：
    - Proposes an LLM-driven framework for conversational interaction in Autonomous Driving Systems (ADS), integrating an LLM-based interaction layer with the Autoware software stack.
    - Introduces a three-component methodology: a taxonomization of interaction categories, an application-centric Domain Specific Language (DSL) for command translation, and a safety-preserving validation layer.
    - Employs a two-stage LLM architecture to ensure high transparency and provide execution feedback, with evaluation confirming timing efficiency and translation robustness.

- [SGDrive: Scene-to-Goal Hierarchical World Cognition for Autonomous Driving](https://arxiv.org/abs/2601.05640)
  - Jingyu Li, Junjie Wu, Dongnan Hu, Xiangkai Huang, Bin Sun, Zhihui Hao, Xianpeng Lang, Xiatian Zhu, Li Zhang
  - Publish Date: 2026.01.09
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes SGDrive, a novel framework that structures a Vision-Language Model's (VLM) representation learning around a driving-specific scene-agent-goal hierarchy to mirror human driving cognition.
    - Addresses limitations of generalist VLMs by providing structured spatial-temporal representations for safe trajectory planning, integrating multi-level information into a compact format.
    - Achieves state-of-the-art performance among camera-only methods on the NAVSIM benchmark, validating the effectiveness of hierarchical knowledge structuring for adapting VLMs to autonomous driving.

- [LatentVLA: Efficient Vision-Language Models for Autonomous Driving via Latent Action Prediction](https://arxiv.org/abs/2601.05611)
  - Chengen Xie, Bin Sun, Tianyu Li, Junjie Wu, Zhihui Hao, XianPeng Lang, Hongyang Li
  - Publish Date: 2026.01.09
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - LatentVLA, a novel framework using self-supervised latent action prediction to train Vision-Language-Action (VLA) models without language annotations, eliminating linguistic bias.
    - It transfers VLA generalization to efficient vision-based networks via knowledge distillation, achieving robust performance and real-time efficiency.
    - Establishes a new state-of-the-art on the NAVSIM benchmark (PDMS score of 92.4) and shows strong zero-shot generalization on nuScenes.

- [ThinkDrive: Chain-of-Thought Guided Progressive Reinforcement Learning Fine-Tuning for Autonomous Driving](https://arxiv.org/abs/2601.04714)
  - Chang Zhao, Zheming Yang, Yunqing Hu, Qi Guo, Zijian Wang, Pengcheng Li, Wen Ji
  - Publish Date: 2026.01.08
  - Task: Planning
  - Summary：
    - ThinkDrive, a Chain-of-Thought (CoT) guided progressive reinforcement learning fine-tuning framework for autonomous driving that synergizes explicit reasoning with difficulty-aware adaptive policy optimization.
    - The method employs a two-stage training strategy: first performing supervised fine-tuning (SFT) using CoT explanations, then applying progressive RL with a difficulty-aware adaptive policy optimizer.
    - Evaluation on a public dataset shows ThinkDrive outperforms strong RL baselines and a 2B-parameter model trained with this method surpasses the larger GPT-4o on the exam metric.

- [UniDrive-WM: Unified Understanding, Planning and Generation World Model For Autonomous Driving](https://arxiv.org/abs/2601.04453)
  - Zhexiao Xiong, Xin Ye, Burhan Yaman, Sheng Cheng, Yiren Lu, Jingru Luo, Nathan Jacobs, Liu Ren
  - Publisher: Washington University in St. Louis, Bosch Research
  - Publish Date: 2026.01.07
  - Project Page: [UniDrive-WM](https://unidrive-wm.github.io/UniDrive-WM)
  - Task: Planning, Generation
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - UniDrive-WM, a unified VLM-based world model that jointly performs driving-scene understanding, trajectory planning, and trajectory-conditioned future image generation within a single architecture.
    - The model's predicted trajectory conditions a VLM-based image generator to produce plausible future frames, providing supervisory signals that enhance understanding and iteratively refine trajectory generation.
    - Experiments on Bench2Drive show improvements of 5.9% in L2 trajectory error and 9.2% in collision rate over previous methods, demonstrating advantages of integrating reasoning, planning, and generative modeling.

- [A Vision-Language-Action Model with Visual Prompt for OFF-Road Autonomous Driving](https://arxiv.org/abs/2601.03519)
  - Liangdong Zhang, Yiming Nie, Haoyang Li, Fanjie Kong, Baobao Zhang, Shunxin Huang, Kai Fu, Chen Min, Liang Xiao
  - Publish Date: 2026.01.07
  - Task: Planning
  - Datasets: [RELLIS-3D](https://github.com/unmannedlab/RELLIS-3D)
  - Summary：
    - Proposes OFF-EMMA, an end-to-end multimodal framework for off-road autonomous driving, addressing insufficient spatial perception and unstable reasoning in VLA models.
    - Introduces a visual prompt block using semantic segmentation masks to enhance spatial understanding and a chain-of-thought with self-consistency (COT-SC) reasoning strategy to improve planning robustness.

- [FROST-Drive: Scalable and Efficient End-to-End Driving with a Frozen Vision Encoder](https://arxiv.org/abs/2601.03460)
  - Zeyu Dong, Yimin Zhu, Yu Wu, Yu Sun
  - Publish Date: 2026.01.06
  - Task: End-to-End
  - Datasets: [Waymo Open E2E Dataset](https://waymo.com/open/)
  - Summary：
    - FROST-Drive, a novel End-to-End (E2E) architecture that preserves the generalization of a pretrained Vision-Language Model (VLM) by keeping its vision encoder frozen.
    - The model combines the frozen encoder with a transformer-based adapter and a GRU-based decoder for waypoint generation, optimized with a custom loss for Rater Feedback Score (RFS).
    - Demonstrates superior performance on the Waymo Open E2E Dataset, showing that leveraging a frozen, generalist VLM encoder is more effective for robust driving than full fine-tuning.

- [DrivingGen: A Comprehensive Benchmark for Generative Video World Models in Autonomous Driving](https://arxiv.org/abs/2601.01528)
  - Yang Zhou, Hao Shao, Letian Wang, Zhuofan Zong, Hongsheng Li, Steven L. Waslander
  - Publisher: University of Toronto, Shanghai AI Laboratory, The Chinese University of Hong Kong
  - Publish Date: 2026.01.04
  - Task: Evaluation
  - Datasets: [DrivingGen](https://arxiv.org/abs/2601.01528)
  - Summary：
    - DrivingGen, the first comprehensive benchmark for generative driving world models, combining a diverse evaluation dataset with a suite of new metrics.
    - The benchmark assesses visual realism, trajectory plausibility, temporal coherence, and controllability to foster reliable and deployable driving world models.
    - Evaluation of 14 state-of-the-art models reveals trade-offs between general models and driving-specific ones, offering a unified framework for scalable simulation and planning.

- [Dichotomous Diffusion Policy Optimization](https://arxiv.org/abs/2601.00898)
  - Ruiming Liang, Yinan Zheng, Kexin Zheng, Tianyi Tan, Jianxiong Li, Liyuan Mao, Zhihao Wang, Guang Chen, Hangjun Ye, Jingjing Liu, Jinqiao Wang, Xianyuan Zhan
  - Publish Date: 2025.12.31
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes DIPOLE (Dichotomous diffusion Policy improvement), a novel RL algorithm for stable and controllable diffusion policy optimization by decomposing the optimal policy into a pair of dichotomous policies for reward maximization and minimization.
    - Enables flexible control over greediness during inference by linearly combining the scores of the learned dichotomous policies.
    - Demonstrates effectiveness in offline and offline-to-online RL settings (ExORL, OGBench) and for training a large vision-language-action model for end-to-end autonomous driving on the NAVSIM benchmark.

- [LSRE: Latent Semantic Rule Encoding for Real-Time Semantic Risk Detection in Autonomous Driving](https://arxiv.org/abs/2512.24712)
  - Qian Cheng, Weitao Zhou, Cheng Jing, Nanshan Deng, Junze Wen, Zhaoyang Liu, Kun Jiang, Diange Yang
  - Publish Date: 2025.12.31
  - Task: Perception
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - LSRE, a Latent Semantic Rule Encoding framework that converts sparsely sampled VLM judgments into decision boundaries within a recurrent world model's latent space for real-time semantic risk assessment.
    - Enables real-time semantic risk detection at 10 Hz without per-frame VLM queries, achieving accuracy comparable to a large VLM baseline with earlier hazard anticipation and low latency.
    - Demonstrates generalization to rarely seen semantic-similar test cases, indicating language-guided latent classification is an effective mechanism for semantic safety monitoring.

- [Counterfactual VLA: Self-Reflective Vision-Language-Action Model with Adaptive Reasoning](https://arxiv.org/abs/2512.24426)
  - Zhenghao "Mark" Peng, Wenhao Ding, Yurong You, Yuxiao Chen, Wenjie Luo, Thomas Tian, Yulong Cao, Apoorva Sharma, Danfei Xu, Boris Ivanovic, Boyi Li, Bolei Zhou, Yan Wang, Marco Pavone
  - Publish Date: 2025.12.30
  - Task: Planning
  - Summary：
    - Introduces Counterfactual VLA (CF-VLA), a self-reflective VLA framework that enables reasoning about and revising planned actions before execution via counterfactual reasoning.
    - Proposes a rollout-filter-label pipeline to mine high-value scenes and label counterfactual reasoning traces for efficient training.
    - Demonstrates improvements in trajectory accuracy (up to 17.6%) and safety metrics (20.5%), with adaptive reasoning enabled only in challenging scenarios.

- [Spatial-aware Vision Language Model for Autonomous Driving](https://arxiv.org/abs/2512.24331)
  - Weijie Wei, Zhipeng Luo, Ling Feng, Venice Erin Liong
  - Publish Date: 2025.12.30
  - Task: Perception
  - Summary：
    - LVLDrive (LiDAR-Vision-Language), a novel framework designed to upgrade existing Vision-Language Models (VLMs) with robust 3D metric spatial understanding for autonomous driving by incorporating LiDAR point clouds as an extra input modality.
    - Introduces a Gradual Fusion Q-Former to incrementally inject LiDAR features, mitigating catastrophic disturbance to pre-trained VLMs and preserving their existing knowledge base.
    - Develops a spatial-aware question-answering (SA-QA) dataset to explicitly teach the model advanced 3D perception and reasoning capabilities, achieving superior performance on driving benchmarks.

- [DriveLaW:Unifying Planning and Video Generation in a Latent Driving World](https://arxiv.org/abs/2512.23421)
  - Tianze Xia, Yongkang Li, Lijun Zhou, Jingfeng Yao, Kaixin Xiong, Haiyang Sun, Bing Wang, Kun Ma, Guang Chen, Hangjun Ye, Wenyu Liu, Xinggang Wang
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2025.12.29
  - Task: Planning, Generation
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - DriveLaW, a novel paradigm that unifies video generation and motion planning for autonomous driving by directly injecting latent representations from a video generator into a planner.
    - The framework consists of DriveLaW-Video, a world model for high-fidelity forecasting, and DriveLaW-Act, a diffusion planner for generating consistent trajectories, both optimized via a three-stage progressive training strategy.
    - Achieves state-of-the-art results, significantly advancing video prediction metrics and setting a new record on the NAVSIM planning benchmark.

- [ColaVLA: Leveraging Cognitive Latent Reasoning for Hierarchical Parallel Trajectory Planning in Autonomous Driving](https://arxiv.org/abs/2512.22939)
  - Qihang Peng, Xuesong Chen, Chenye Yang, Shaoshuai Shi, Hongsheng Li
  - Publisher: The Chinese University of Hong Kong, Shanghai AI Laboratory
  - Publish Date: 2025.12.28
  - Project Page: [ColaVLA](https://pqh22.github.io/projects/ColaVLA/index.html)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - ColaVLA, a unified vision-language-action framework that transfers reasoning from text to a latent space for efficient trajectory planning.
    - Introduces a Cognitive Latent Reasoner for compact, decision-oriented scene understanding and a Hierarchical Parallel Planner for single-pass, causality-consistent trajectory generation.
    - Achieves state-of-the-art performance on the nuScenes benchmark in open-loop and closed-loop settings with improved efficiency and robustness.

- [KnowVal: A Knowledge-Augmented and Value-Guided Autonomous Driving System](https://arxiv.org/abs/2512.20299)
  - Zhongyu Xia, Wenhao Chen, Yongtao Wang, Ming-Hsuan Yang
  - Publish Date: 2025.12.23
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Proposes KnowVal, an autonomous driving system integrating visual-language reasoning with a comprehensive driving knowledge graph and an LLM-based retrieval mechanism.
    - Develops a human-preference dataset and a Value Model to guide interpretable, value-aligned trajectory assessment.
    - Achieves state-of-the-art planning performance, including the lowest collision rate on nuScenes and top results on Bench2Drive.

- [WorldRFT: Latent World Model Planning with Reinforcement Fine-Tuning for Autonomous Driving](https://arxiv.org/abs/2512.19133)
  - Pengxuan Yang, Ben Lu, Zhongpu Xia, Chao Han, Yinfeng Gao, Teng Zhang, Kun Zhan, XianPeng Lang, Yupeng Zheng, Qichao Zhang
  - Publish Date: 2025.12.22
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - WorldRFT, a planning-oriented latent world model framework that aligns scene representation learning with planning via hierarchical decomposition and local-aware interactive refinement, augmented by reinforcement learning fine-tuning (RFT).
    - Introduces Group Relative Policy Optimization (GRPO) with trajectory Gaussianization and collision-aware rewards to fine-tune the driving policy for safety improvements.
    - Achieves state-of-the-art performance, reducing collision rates by 83% on nuScenes and attaining competitive camera-only performance on NavSim compared to LiDAR-based SOTA methods.

- [InDRiVE: Reward-Free World-Model Pretraining for Autonomous Driving via Latent Disagreement](https://arxiv.org/abs/2512.18850)
  - Feeza Khan Khanzada, Jaerock Kwon
  - Publisher: University of Michigan-Dearborn
  - Publish Date: 2025.12.21
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - InDRiVE, a DreamerV3-style model-based reinforcement learning agent for autonomous driving that performs reward-free pretraining using only intrinsic motivation derived from latent ensemble disagreement.
    - The framework uses disagreement as a proxy for epistemic uncertainty to drive exploration and learns a planner-free exploration policy directly from the learned world model.
    - After intrinsic pretraining, the agent demonstrates strong zero-shot robustness and robust few-shot adaptation for downstream tasks like lane following and collision avoidance in CARLA across various towns and traffic densities.

- [LLaViDA: A Large Language Vision Driving Assistant for Explicit Reasoning and Enhanced Trajectory Planning](https://arxiv.org/abs/2512.18211)
  - Yudong Liu, Spencer Hallyburton, Jiwoo Kim, Yueqian Lin, Yiming Li, Qinsi Wang, Hui Ye, Jingwei Sun, Miroslav Pajic, Yiran Chen, Hai Li
  - Publish Date: 2025.12.20
  - Code: [LLaViDA](https://github.com/)
  - Task: Planning
  - Datasets: [NuScenes](https://www.nuscenes.org/)
  - Summary：
    - LLaViDA, a Large Language Vision Driving Assistant that leverages a Vision-Language Model (VLM) for object motion prediction, semantic grounding, and chain-of-thought reasoning for trajectory planning.
    - Employs a two-stage training pipeline of supervised fine-tuning followed by Trajectory Preference Optimization (TPO) to enhance scene understanding and planning.
    - Achieves state-of-the-art performance on the NuScenes benchmark for open-loop trajectory planning, with an average L2 error of 0.31 m and a 0.10% collision rate.

- [Driving in Corner Case: A Real-World Adversarial Closed-Loop Evaluation Platform for End-to-End Autonomous Driving](https://arxiv.org/abs/2512.16055)
  - Jiaheng Geng, Jiatong Du, Xinyu Zhang, Ye Li, Panqu Wang, Yanjun Huang
  - Publish Date: 2025.12.18
  - Task: Evaluation
  - Summary：
    - Proposes a closed-loop evaluation platform for end-to-end autonomous driving that generates adversarial interactions in real-world scenes to create safety-critical corner cases.
    - The platform uses a flow matching-based real-world image generator and an adversarial traffic policy to efficiently model challenging interactions and evaluate models like UniAD and VAD.

- [OccSTeP: Benchmarking 4D Occupancy Spatio-Temporal Persistence](https://arxiv.org/abs/2512.15621)
  - Yu Zheng, Jie Hu, Kailun Yang, Jiaming Zhang
  - Publish Date: 2025.12.17
  - Code: [OccSTeP](https://github.com/FaterYU/OccSTeP)
  - Task: Evaluation
  - Summary：
    - Introduces the concept of 4D Occupancy Spatio-Temporal Persistence (OccSTeP), addressing reactive forecasting ("what will happen next") and proactive forecasting ("what would happen given a specific future action").
    - Proposes OccSTeP-WM, a tokenizer-free world model with a linear-complexity attention backbone and recurrent state-space module for robust, online inference even with missing or noisy historical input.
    - Establishes a new OccSTeP benchmark with challenging scenarios, reporting significant gains in semantic mIoU (+6.56%) and occupancy IoU (+9.26%).

- [OmniDrive-R1: Reinforcement-driven Interleaved Multi-modal Chain-of-Thought for Trustworthy Vision-Language Autonomous Driving](https://arxiv.org/abs/2512.14044)
  - Zhenguo Zhang, Haohan Zheng, Yishen Wang, Le Xu, Tianchen Deng, Xuefeng Chen, Qu Chen, Bo Zhang, Wuxiong Huang
  - Publish Date: 2025.12.16
  - Task: End-to-End
  - Datasets: [DriveLMM-o1](https://github.com/ayesha-ishaq/DriveLMM-o1)
  - Summary：
    - OmniDrive-R1, an end-to-end VLM framework for autonomous driving, introduces an interleaved Multi-modal Chain-of-Thought (iMCoT) mechanism to unify perception and reasoning.
    - The core innovation is a Reinforcement-driven visual grounding capability, enabled by a two-stage RL pipeline and the Clip-GRPO algorithm, which uses an annotation-free, process-based grounding reward.
    - The model significantly improves reasoning, raising the overall score from 51.77% to 80.35% and final answer accuracy from 37.81% to 73.62% on DriveLMM-o1 compared to the Qwen2.5VL-7B baseline.

- [MindDrive: A Vision-Language-Action Model for Autonomous Driving via Online Reinforcement Learning](https://arxiv.org/abs/2512.13636)
  - Haoyu Fu, Diankun Zhang, Zongchuang Zhao, Jianfeng Cui, Hongwei Xie, Bing Wang, Guang Chen, Dingkang Liang, Xiang Bai
  - Publish Date: 2025.12.15
  - Project Page: [MindDrive](https://xiaomi-mlab.github.io/MindDrive/)
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - MindDrive, a Vision-Language-Action (VLA) framework for autonomous driving that uses online reinforcement learning to address limitations of Imitation Learning like distribution shift.
    - It features an LLM with two LoRA parameter sets: a Decision Expert for reasoning and an Action Expert to map decisions to trajectories, enabling trial-and-error learning over discrete linguistic decisions.
    - Achieves a Driving Score of 78.04 and Success Rate of 55.09% on the Bench2Drive benchmark using the lightweight Qwen-0.5B LLM.

- [DrivePI: Spatial-aware 4D MLLM for Unified Autonomous Driving Understanding, Perception, Prediction and Planning](https://arxiv.org/abs/2512.12799)
  - Zhe Liu, Runhui Huang, Rui Yang, Siming Yan, Zining Wang, Lu Hou, Di Lin, Xiang Bai, Hengshuang Zhao
  - Publish Date: 2025.12.14
  - Code: [DrivePI](https://github.com/happinesslz/DrivePI)
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - DrivePI, a spatial-aware 4D MLLM serving as a unified Vision-Language-Action (VLA) framework for autonomous driving, jointly performs spatial understanding, 3D perception, prediction, and planning through end-to-end optimization.
    - The method integrates point clouds, multi-view images, and language instructions, and uses a data engine to generate text-occupancy and text-flow QA pairs for 4D spatial understanding.
    - With only a 0.5B Qwen2.5 backbone, DrivePI as a single model matches or exceeds existing VLA and specialized VA models in key metrics across nuScenes and OpenOcc benchmarks.

- [From Human Intention to Action Prediction: Intention-Driven End-to-End Autonomous Driving](https://arxiv.org/abs/2512.12302)
  - Huan Zheng, Yucheng Zhou, Tianyi Yan, Jiayi Su, Hongjun Chen, Dubing Chen, Xingtai Gui, Wencheng Han, Runzhou Tao, Zhongying Qiu, Jianfei Yang, Jianbing Shen
  - Publish Date: 2025.12.13
  - Task: End-to-End
  - Datasets: [Intention-Drive](https://arxiv.org/abs/2512.12302)
  - Summary：
    - Introduces Intention-Drive, a comprehensive benchmark and dataset for Intention-Driven End-to-End Autonomous Driving, designed to bridge the gap in interpreting high-level human intentions.
    - Proposes the Imagined Future Alignment (IFA), a novel evaluation protocol using generative world models to assess semantic goal fulfillment beyond geometric accuracy.
    - Explores two solution paradigms—an end-to-end vision-language planner and a hierarchical agent-based framework—which demonstrate superior alignment with human intentions compared to existing models.

- [FutureX: Enhance End-to-End Autonomous Driving via Latent Chain-of-Thought World Model](https://arxiv.org/abs/2512.11226)
  - Hongbin Lin, Yiming Yang, Yifan Zhang, Chaoda Zheng, Jie Feng, Sheng Wang, Zhennan Wang, Shijia Chen, Boyang Wang, Yu Zhang, Xianming Liu, Shuguang Cui, Zhen Li
  - Publish Date: 2025.12.12
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - FutureX, a CoT-driven pipeline that enhances end-to-end planners via future scene latent reasoning and trajectory refinement.
    - Introduces an Auto-think Switch to decide between an Instant mode for simple scenes and a Thinking mode for complex reasoning via a Latent World Model.
    - Demonstrates substantial performance gains, such as a 6.2 PDMS improvement for TransFuser on NAVSIM, by producing more rational plans with fewer collisions.

- [Towards Efficient and Effective Multi-Camera Encoding for End-to-End Driving](https://arxiv.org/abs/2512.10947)
  - Jiawei Yang, Ziyu Chen, Yurong You, Yan Wang, Yiming Li, Yuxiao Chen, Boyi Li, Boris Ivanovic, Marco Pavone, Yue Wang
  - Publisher: Stanford University, NVIDIA
  - Publish Date: 2025.12.11
  - Project Page: [Towards Efficient and Effective Multi-Camera Encoding for End-to-End Driving](https://jiawei-yang.github.io/Flex/)
  - Task: End-to-End
  - Summary：
    - Presents Flex, an efficient and effective geometry-agnostic scene encoder for multi-camera data in end-to-end autonomous driving, using a small set of learnable scene tokens to jointly encode information across cameras and timesteps.
    - Achieves 2.2x greater inference throughput and improved driving performance on a large-scale proprietary dataset compared to state-of-the-art methods, challenging the necessity of explicit 3D inductive biases like BEV or occupancy.
    - Demonstrates that the compact scene tokens develop an emergent capability for scene decomposition without explicit supervision, offering a more scalable and data-driven path for future systems.

- [SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving](https://arxiv.org/abs/2512.10719)
  - Peizheng Li, Zhenghao Zhang, David Holtz, Hang Yu, Yutong Yang, Yuzhi Lai, Rui Song, Andreas Geiger, Andreas Zell
  - Publisher: University of Tübingen
  - Publish Date: 2025.12.11
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - SpaceDrive, a spatial-aware VLM-based driving framework that treats spatial information as explicit positional encodings instead of textual digit tokens for joint semantic and spatial reasoning.
    - Employs a universal positional encoder for 3D coordinates from multi-view depth, historical ego-states, and text prompts, enhancing visual tokens and enabling direct trajectory coordinate regression.
    - Achieves state-of-the-art open-loop performance on nuScenes and a Driving Score of 78.02 on the Bench2Drive closed-loop benchmark among VLM-based methods.

- [Latent Chain-of-Thought World Modeling for End-to-End Driving](https://arxiv.org/abs/2512.10226)
  - Shuhan Tan, Kashyap Chitta, Yuxiao Chen, Ran Tian, Yurong You, Yan Wang, Wenjie Luo, Yulong Cao, Philipp Krahenbuhl, Marco Pavone, Boris Ivanovic
  - Publish Date: 2025.12.11
  - Task: End-to-End
  - Summary：
    - Latent-CoT-Drive (LCDrive): a model that expresses chain-of-thought (CoT) reasoning in a latent language that captures possible outcomes of driving actions, unifying reasoning and decision making in an action-aligned latent space.
    - The model reasons by interleaving action-proposal tokens and world model tokens, which are grounded in a learned latent world model to express future outcomes.
    - The approach is cold-started with supervision from ground-truth future rollouts and then post-trained with closed-loop reinforcement learning, achieving faster inference and better trajectory quality on a large-scale end-to-end driving benchmark.

- [UniUGP: Unifying Understanding, Generation, and Planing For End-to-end Autonomous Driving](https://arxiv.org/abs/2512.09864)
  - Hao Lu, Ziyang Liu, Guangfeng Jiang, Yuanfei Luo, Sheng Chen, Yangang Zhang, Ying-Cong Chen
  - Publish Date: 2025.12.10
  - Project Page: [UniUGP](https://seed-uniugp.github.io/)
  - Task: End-to-End
  - Summary：
    - Proposes UniUGP, a unified Understanding-Generation-Planning framework that synergizes scene reasoning, future video generation, and trajectory planning through a hybrid expert architecture.
    - Introduces a four-stage training strategy across multiple AD datasets to progressively build capabilities, demonstrating state-of-the-art performance and superior generalization to long-tail scenarios.

- [COVLM-RL: Critical Object-Oriented Reasoning for Autonomous Driving Using VLM-Guided Reinforcement Learning](https://arxiv.org/abs/2512.09349)
  - Lin Li, Yuxin Cai, Jianwu Fang, Jianru Xue, Chen Lv
  - Publish Date: 2025.12.10
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - COVLM-RL, a novel end-to-end driving framework integrating Critical Object-oriented reasoning with VLM-guided Reinforcement Learning to address generalization, efficiency, and interpretability.
    - Introduces a Chain-of-Thought prompting strategy for the VLM to reason over critical traffic elements, generating semantic decision priors that reduce input dimensionality and inject task knowledge into RL.
    - Proposes a consistency loss to align the VLM's semantic plans with the RL agent's continuous control outputs, improving interpretability and training stability.

- [Astra: General Interactive World Model with Autoregressive Denoising](https://arxiv.org/abs/2512.08931)
  - Yixuan Zhu, Jiaqi Feng, Wenzhao Zheng, Yuan Gao, Xin Tao, Pengfei Wan, Jie Zhou, Jiwen Lu
  - Publish Date: 2025.12.09
  - Task: Generation
  - Summary：
    - Astra, an interactive general world model that generates real-world futures for diverse scenarios (e.g., autonomous driving, robot grasping) with precise action interactions.
    - Introduces an autoregressive denoising architecture with temporal causal attention and a noise-augmented history memory to balance responsiveness with temporal coherence.
    - Proposes an action-aware adapter and a mixture of action experts to enable precise control and versatility across tasks like exploration, manipulation, and camera control.

- [A Multi-Agent LLM Framework for Design Space Exploration in Autonomous Driving Systems](https://arxiv.org/abs/2512.08476)
  - Po-An Shih, Shao-Hua Wang, Yung-Che Li, Chia-Heng Tu, Chih-Han Chang
  - Publish Date: 2025.12.09
  - Task: Planning
  - Summary：
    - A multi-agent, large language model (LLM)-based design space exploration (DSE) framework for autonomous driving systems, integrating multi-modal reasoning with 3D simulation and profiling tools.
    - Automates the interpretation of execution outputs and guides system design exploration using specialized LLM agents for user input, design generation, execution orchestration, and output analysis.
    - Evaluated on a robotaxi case study, the framework identifies more Pareto-optimal, cost-efficient solutions with reduced navigation time compared to a genetic algorithm baseline under the same exploration budget.

- [Spatial Retrieval Augmented Autonomous Driving](https://arxiv.org/abs/2512.06865)
  - Xiaosong Jia, Chenhe Zhang, Yule Jiang, Songbur Wong, Zhiyuan Zhang, Chen Chen, Shaofeng Zhang, Xuanhe Zhou, Xue Yang, Junchi Yan, Yu-Gang Jiang
  - Publish Date: 2025.12.07
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes a spatial retrieval paradigm for autonomous driving, using offline retrieved geographic images (e.g., from Google Maps) as an additional input to enhance perception under poor visibility.
    - Extends the nuScenes dataset with aligned geographic images and establishes baselines across five core tasks: detection, mapping, occupancy prediction, planning, and world modeling.
    - Demonstrates the plug-and-play nature of the approach, showing performance enhancements for certain tasks without requiring additional sensors.

- [WAM-Diff: A Masked Diffusion VLA Framework with MoE and Online Reinforcement Learning for Autonomous Driving](https://arxiv.org/abs/2512.11872)
  - Mingwang Xu, Jiahao Cui, Feipeng Cai, Hanlin Shang, Zhihao Zhu, Shan Luan, Yifang Xu, Neng Zhang, Yaoyi Li, Jia Cai, Siyu Zhu
  - Publisher: Fudan University
  - Publish Date: 2025.12.06
  - Project Page: [WAM-Diff](https://github.com/fudan-generative-vision/WAM-Diff)
  - Code: [WAM-Diff](https://github.com/fudan-generative-vision/WAM-Diff)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - WAM-Diff, a Vision-Language-Action (VLA) framework that employs masked diffusion to iteratively refine a discrete sequence for future ego-trajectory generation in autonomous driving.
    - Features three key innovations: adaptation of masked diffusion for flexible decoding, scalable capacity via a sparse Mixture of Experts (MoE) trained on motion prediction and VQA, and online reinforcement learning using Group Sequence Policy Optimization (GSPO).
    - Achieves state-of-the-art performance on NAVSIM benchmarks (91.0 PDMS on v1, 89.7 EPDMS on v2), demonstrating masked diffusion as a promising alternative to autoregressive and continuous diffusion policies.

- [Are AI-Generated Driving Videos Ready for Autonomous Driving? A Diagnostic Evaluation Framework](https://arxiv.org/abs/2512.06376)
  - Xinhao Xiang, Abhijeet Rastogi, Jiawei Zhang
  - Publish Date: 2025.12.06
  - Task: Generation
  - Datasets: [ADGV-Bench](https://arxiv.org/abs/2512.06376)
  - Summary：
    - Presents a diagnostic framework to evaluate the reliability of AI-generated driving videos (AIGVs) for training and evaluating autonomous driving models.
    - Introduces ADGV-Bench, a benchmark with human annotations and dense labels for perception tasks, and ADGVE, a driving-aware evaluator for scoring video quality.
    - Shows that filtering raw AIGVs with the proposed evaluator improves video quality metrics and downstream AD model performance, turning AIGVs into a beneficial data complement.

- [WAM-Flow: Parallel Coarse-to-Fine Motion Planning via Discrete Flow Matching for Autonomous Driving](https://arxiv.org/abs/2512.06112)
  - Yifang Xu, Jiahao Cui, Feipeng Cai, Zhihao Zhu, Hanlin Shang, Shan Luan, Mingwang Xu, Neng Zhang, Yaoyi Li, Jia Cai, Siyu Zhu
  - Publisher: Fudan University, Yinwang
  - Publish Date: 2025.12.05
  - Code: [WAM-Flow](https://github.com/fudan-generative-vision/WAM-Flow)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - The paper introduces the first discrete flow matching architecture for autonomous driving, which achieves low-latency, parallel, and coarse-to-fine motion planning.

- [BeLLA: End-to-End Birds Eye View Large Language Assistant for Autonomous Driving](https://arxiv.org/abs/2512.06096)
  - Karthik Mohan, Sonam Singh, Amit Arvind Kale
  - Publish Date: 2025.12.05
  - Task: VQA
  - Datasets: [NuScenes-QA](https://www.nuscenes.org/), [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary：
    - BeLLA, an end-to-end architecture connecting unified 360° BEV representations with a large language model for question answering in autonomous driving.
    - Outperforms existing approaches on tasks requiring spatial reasoning, such as relative object positioning and behavioral understanding, achieving up to +9.3% absolute improvement.
    - Evaluated on NuScenes-QA and DriveLM benchmarks, demonstrating competitive performance across a diverse range of questions.

- [From Segments to Scenes: Temporal Understanding in Autonomous Driving via Vision-Language Model](https://arxiv.org/abs/2512.05277)
  - Kevin Cannons, Saeed Ranjbar Alvar, Mohammad Asiful Hossain, Ahmad Rezaei, Mohsen Gholami, Alireza Heidarikhazaei, Zhou Weimin, Yong Zhang, Mohammad Akbari
  - Publish Date: 2025.12.04
  - Project Page: [TAD](https://huggingface.co/datasets/vbdai/TAD)
  - Code: [TAD](https://github.com/vbdi/tad_bench)
  - Task: Reasoning
  - Datasets: [TAD](https://huggingface.co/datasets/vbdai/TAD)
  - Summary：
    - Introduces the Temporal Understanding in Autonomous Driving (TAD) benchmark, comprising nearly 6,000 QA pairs across 7 tasks, to evaluate VLMs on ego-centric driving footage.
    - Benchmarks 9 generalist and specialist models, finding substandard accuracy due to imperfect fine-grained motion understanding.
    - Proposes two training-free solutions, Scene-CoT and TCogMap, which improve average accuracy on TAD by up to 17.72% when integrated with existing VLMs.

- [E3AD: An Emotion-Aware Vision-Language-Action Model for Human-Centric End-to-End Autonomous Driving](https://arxiv.org/abs/2512.04733)
  - Yihong Tang, Haicheng Liao, Tong Nie, Junlin He, Ao Qu, Kehua Chen, Wei Ma, Zhenning Li, Lijun Sun, Chengzhong Xu
  - Publish Date: 2025.12.04
  - Task: End-to-End
  - Summary：
    - Proposes E3AD, an emotion-aware Vision-Language-Action (VLA) framework for Open-Domain End-to-End (OD-E2E) autonomous driving, which interprets free-form commands, infers passenger emotion, and plans trajectories.
    - Introduces a continuous Valence-Arousal-Dominance (VAD) emotion model and a dual-pathway spatial reasoning module for enhanced semantic understanding and human-like spatial cognition.
    - Employs a consistency-oriented training scheme combining modality pretraining with preference-based alignment, achieving state-of-the-art results in emotion estimation and improved visual grounding and planning.

- [dVLM-AD: Enhance Diffusion Vision-Language-Model for Driving via Controllable Reasoning](https://arxiv.org/abs/2512.04459)
  - Yingzi Ma, Yulong Cao, Wenhao Ding, Shuibai Zhang, Yan Wang, Boris Ivanovic, Ming Jiang, Marco Pavone, Chaowei Xiao
  - Publish Date: 2025.12.04
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [WOD-E2E](https://waymo.com/open/)
  - Summary：
    - dVLM-AD, a diffusion-based vision-language model that unifies perception, structured reasoning, and low-level planning for end-to-end driving.
    - Introduces a controllable and reliable framework using discrete diffusion with bidirectional attention, addressing consistency and controllability issues in autoregressive VLMs.
    - Achieves improved behavior-trajectory consistency and planning performance on long-tail scenarios, outperforming AR-based baselines.

- [MindDrive: An All-in-One Framework Bridging World Models and Vision-Language Model for End-to-End Autonomous Driving](https://arxiv.org/abs/2512.04441)
  - Bin Sun, Yaoguang Cao, Yan Wang, Rui Wang, Jiachen Shang, Xiejie Feng, Jiayi Lu, Jia Shi, Shichun Yang, Xiaoyu Yan, Ziying Song
  - Publish Date: 2025.12.04
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - MindDrive, a harmonized framework integrating high-quality trajectory generation with comprehensive decision reasoning for End-to-End Autonomous Driving.
    - Proposes a structured reasoning paradigm of "context simulation - candidate generation - multi-objective trade-off", featuring a Future-aware Trajectory Generator (FaTG) and a VLM-oriented Evaluator (VLoE).
    - Achieves state-of-the-art performance on NAVSIM benchmarks, enhancing safety, compliance, and generalization through reasoned, human-aligned decision making.

- [Think Before You Drive: World Model-Inspired Multimodal Grounding for Autonomous Vehicles](https://arxiv.org/abs/2512.03454)
  - Haicheng Liao, Huanming Shen, Bonan Wang, Yongkang Li, Yihong Tang, Chengyue Wang, Dingyi Zhuang, Kehua Chen, Hai Yang, Chengzhong Xu, Zhenning Li
  - Publish Date: 2025.12.03
  - Task: Perception
  - Datasets: [Talk2Car](https://github.com/talk2car/Talk2Car)
  - Summary：
    - Proposes ThinkDeeper, a framework for visual grounding in autonomous driving that uses a Spatial-Aware World Model (SA-WM) to reason about future spatial states for disambiguating context-dependent instructions.
    - Introduces DrivePilot, a multi-source visual grounding dataset for autonomous driving, with semantic annotations generated via a RAG and Chain-of-Thought prompted LLM pipeline.
    - Demonstrates state-of-the-art performance, ranking #1 on the Talk2Car leaderboard and outperforming baselines on DrivePilot, MoCAD, and RefCOCO benchmarks, with strong robustness in challenging scenes.

- [Driving Beyond Privilege: Distilling Dense-Reward Knowledge into Sparse-Reward Policies](https://arxiv.org/abs/2512.04279)
  - Feeza Khan Khanzada, Jaerock Kwon
  - Publisher: University of Michigan-Dearborn
  - Publish Date: 2025.12.03
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes reward-privileged world model distillation, a two-stage framework where a teacher agent is trained with dense privileged rewards and its latent dynamics are distilled into a student trained solely on sparse task rewards.
    - Demonstrates that sparse-reward students outperform dense-reward teachers and sparse-from-scratch baselines in CARLA lane-following and overtaking benchmarks, improving generalization on unseen routes.

- [U4D: Uncertainty-Aware 4D World Modeling from LiDAR Sequences](https://arxiv.org/abs/2512.02982)
  - Xiang Xu, Ao Liang, Youquan Liu, Linfeng Li, Lingdong Kong, Ziwei Liu, Qingshan Liu
  - Publisher: S-Lab, Nanyang Technological University
  - Publish Date: 2025.12.02
  - Task: Perception
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/)
  - Summary：
    - U4D, an uncertainty-aware framework for 4D LiDAR world modeling that estimates spatial uncertainty to localize semantically challenging regions.
    - It performs generation in a "hard-to-easy" manner through two stages: uncertainty-region modeling and uncertainty-conditioned completion.
    - Incorporates a mixture of spatio-temporal (MoST) block to ensure temporal coherence, producing geometrically faithful and temporally consistent LiDAR sequences.

- [Lumos: Let there be Language Model System Certification](https://arxiv.org/abs/2512.02966)
  - Isha Chaudhary, Vedaant Jain, Avaljot Singh, Kavya Sachdeva, Sayan Ranu, Gagandeep Singh
  - Publish Date: 2025.12.02
  - Task: Reasoning
  - Summary：
    - Introduces Lumos, the first principled framework for specifying and formally certifying Language Model System (LMS) behaviors, using an imperative probabilistic programming DSL over graphs.
    - Demonstrates Lumos by specifying the first safety specifications for vision-language models (VLMs) in autonomous driving, revealing critical safety failures in a state-of-the-art VLM.
    - Provides a modular and extensible language-based framework that can encode complex relational and temporal specifications, enabling LMS certification to adapt to evolving threats.

- [VLM as Strategist: Adaptive Generation of Safety-critical Testing Scenarios via Guided Diffusion](https://arxiv.org/abs/2512.02844)
  - Xinzheng Wu, Junyi Chen, Naiting Zhong, Yong Shen
  - Publish Date: 2025.12.02
  - Task: Generation
  - Summary：
    - Proposes a safety-critical testing scenario generation framework integrating Vision Language Models (VLMs) with adaptive guided diffusion models for autonomous driving systems.
    - Establishes a three-layer hierarchical architecture: a VLM strategic layer for objective determination, a tactical layer for guidance formulation, and an operational layer for guided diffusion execution.
    - Introduces an adaptive guided diffusion method enabling real-time, precise control of background vehicles in closed-loop simulation for generating realistic, diverse, and interactive safety-critical scenarios.

- [OpenREAD: Reinforced Open-Ended Reasoning for End-to-End Autonomous Driving with LLM-as-Critic](https://arxiv.org/abs/2512.01830)
  - Songyan Zhang, Wenhui Huang, Zhan Chen, Chua Jiahao Collister, Qihang Huang, Chen Lv
  - Publish Date: 2025.12.01
  - Task: End-to-End
  - Summary：
    - OpenREAD, an OPEN-ended REasoning reinforced vision-language model (VLM)-based autonomous driving (AD) framework that enables end-to-end reinforcement fine-tuning (RFT) from high-level reasoning to low-level trajectory planning.
    - Proposes using a large language model (LLM) as a critic in RFT to quantify reasoning quality for open-ended questions, addressing the challenge of reward modeling for scene understanding.
    - Constructs large-scale Chain-of-Thought (CoT) annotations on driving knowledge datasets and shows that joint end-to-end RFT yields substantial improvements in both upstream and downstream tasks, achieving state-of-the-art performance on reasoning and planning benchmarks.

- [RoboDriveVLM: A Novel Benchmark and Baseline towards Robust Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2512.01300)
  - Dacheng Liao, Mengshi Qi, Peng Shu, Zhining Zhang, Yuxin Lin, Liang Liu, Huadong Ma
  - Publish Date: 2025.12.01
  - Task: Evaluation
  - Datasets: [RoboDriveBench](https://arxiv.org/abs/2512.01300)
  - Summary：
    - Introduces RoboDriveBench, the first robustness benchmark for VLM-based end-to-end autonomous driving, evaluating 11 simulated scenarios with sensor and prompt corruptions.
    - Proposes RoboDriveVLM, a novel VLM-based framework that enhances robustness by mapping multimodal data (e.g., lidar, radar) into a unified latent space.
    - Introduces a Test-Time Adaptation method based on cross-modal knowledge distillation to improve system robustness for real-world deployment.

- [CoT4AD: A Vision-Language-Action Model with Explicit Chain-of-Thought Reasoning for Autonomous Driving](https://arxiv.org/abs/2511.22532)
  - Zhaohui Wang, Tengbo Yu, Hao Tang
  - Publish Date: 2025.11.27
  - Task: Reasoning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - CoT4AD, a novel Vision-Language-Action (VLA) framework that introduces explicit Chain-of-Thought (CoT) reasoning to enhance numerical and causal reasoning for autonomous driving.
    - It integrates a perception-question-prediction-action CoT during training to align reasoning and action spaces, and performs implicit CoT reasoning during inference for robust decision-making.
    - Demonstrates state-of-the-art performance in open-loop and closed-loop evaluations on benchmarks like nuScenes and Bench2Drive.

- [RoadSceneBench: A Lightweight Benchmark for Mid-Level Road Scene Understanding](https://arxiv.org/abs/2511.22466)
  - Xiyan Liu, Han Wang, Yuhu Wang, Junjie Cai, Zhe Cao, Jianzhong Yang, Zhen Lu
  - Publish Date: 2025.11.27
  - Project Page: [RoadSceneBench](https://github.com/XiyanLiu/RoadSceneBench)
  - Code: [RoadSceneBench](https://github.com/XiyanLiu/RoadSceneBench)
  - Task: Evaluation
  - Datasets: [RoadSceneBench](https://github.com/XiyanLiu/RoadSceneBench)
  - Summary：
    - RoadSceneBench, a lightweight benchmark for evaluating visual reasoning of mid-level road semantics, focusing on relational understanding and structural consistency.
    - Proposes Hierarchical Relational Reward Propagation with Temporal Consistency (HRRP-T), a training framework for VLMs to enhance spatial coherence and semantic alignment in reasoning.

- [OpenTwinMap: An Open-Source Digital Twin Generator for Urban Autonomous Driving](https://arxiv.org/abs/2511.21925)
  - Alex Richardson, Jonathan Sprinkle
  - Publisher: University of Arizona
  - Publish Date: 2025.11.26
  - Task: Generation
  - Datasets: [OpenStreetMap](https://www.openstreetmap.org)
  - Summary：
    - OpenTwinMap, an open-source, Python-based framework for generating high-fidelity 3D urban digital twins from LiDAR scans and OpenStreetMap data.
    - The framework emphasizes extensibility and parallelization, producing semantically segmented static environment assets for export into Unreal Engine for AV simulation.
    - It aims to lower the barrier for researchers by providing a flexible and scalable pipeline, with current capabilities including OSM/LiDAR preprocessing, road mesh/terrain generation, and preliminary CARLA integration.

- [LaGen: Towards Autoregressive LiDAR Scene Generation](https://arxiv.org/abs/2511.21256)
  - Sizhuo Zhou, Xiaosong Jia, Fanrui Zhang, Junjie Li, Juyong Zhang, Yukang Feng, Jianwen Sun, Songbur Wong, Junqi You, Junchi Yan
  - Publish Date: 2025.11.26
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - LaGen, the first framework for frame-by-frame autoregressive generation of long-horizon LiDAR scenes, starting from a single-frame LiDAR input.
    - Introduces a scene decoupling estimation module to enhance interactive object-level generation and a noise modulation module to mitigate long-horizon error accumulation.
    - Constructs an evaluation protocol on nuScenes, demonstrating superior performance over state-of-the-art LiDAR generation and prediction models, especially on later frames.

- [4DWorldBench: A Comprehensive Evaluation Framework for 3D/4D World Generation Models](https://arxiv.org/abs/2511.19836)
  - Yiting Lu, Wei Luo, Peiyan Tu, Haoran Li, Hanxin Zhu, Zihao Yu, Xingrui Wang, Xinyi Chen, Xinge Peng, Xin Li, Zhibo Chen
  - Publisher: University of Science and Technology of China
  - Publish Date: 2025.11.25
  - Project Page: [4DWorldBench](https://yeppp27.github.io/4DWorldBench.github.io/)
  - Task: Reasoning
  - Datasets: [4DWorldBench](https://yeppp27.github.io/4DWorldBench.github.io/)
  - Summary：
    - Introduces 4DWorldBench, a unified benchmark for evaluating 3D/4D World Generation Models across four key dimensions: Perceptual Quality, Condition-4D Alignment, Physical Realism, and 4D Consistency.
    - Proposes an adaptive evaluation framework that maps multi-modal conditions into a unified textual space and integrates LLM-as-judge, MLLM-as-judge, and network-based methods for comprehensive assessment.

- [AD-R1: Closed-Loop Reinforcement Learning for End-to-End Autonomous Driving with Impartial World Models](https://arxiv.org/abs/2511.20325)
  - Tianyi Yan, Tao Tang, Xingtai Gui, Yongkang Li, Jiasen Zhesng, Weiyao Huang, Lingdong Kong, Wencheng Han, Xia Zhou, Xueyang Zhang, Yifei Zhan, Kun Zhan, Cheng-zhong Xu, Jianbing Shen
  - Publish Date: 2025.11.25
  - Task: End-to-End
  - Summary：
    - Introduces a framework for post-training policy refinement for autonomous driving using an Impartial World Model, designed to overcome optimistic bias in world models used for RL.
    - Proposes a novel Counterfactual Synthesis data pipeline to generate a curriculum of plausible collisions and off-road events, teaching the model to honestly forecast danger.
    - Demonstrates that the framework, using the Impartial World Model as an internal critic, significantly reduces safety violations in simulation and outperforms baselines on a new Risk Foreseeing Benchmark.

- [Learning from Risk: LLM-Guided Generation of Safety-Critical Scenarios with Prior Knowledge](https://arxiv.org/abs/2511.20726)
  - Yuhang Wang, Heye Huang, Zhenhua Xu, Kailai Sun, Baoshen Guo, Jinhua Zhao
  - Publish Date: 2025.11.25
  - Task: Generation
  - Datasets: [CARLA](https://carla.org/), [SMARTS](https://github.com/huawei-noah/SMARTS)
  - Summary：
    - A high-fidelity scenario generation framework integrating a conditional variational autoencoder (CVAE) with a large language model (LLM) for autonomous driving safety validation.
    - The CVAE learns latent traffic structures to generate physically consistent base scenarios, while the LLM acts as an adversarial reasoning engine to guide generation across varying risk levels.
    - The framework increases coverage of high-risk and long-tail events, improves consistency with real-world traffic, and exposes autonomous systems to more challenging interactions than rule- or data-driven methods.

- [DeeAD: Dynamic Early Exit of Vision-Language Action for Efficient Autonomous Driving](https://arxiv.org/abs/2511.20720)
  - Haibo HU, Lianming Huang, Nan Guan, Chun Jason Xue
  - Publish Date: 2025.11.25
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - DeeAD, a training-free, action-guided early-exit framework that accelerates VLA planning by evaluating the physical feasibility of intermediate trajectories against lightweight planning priors.
    - Introduces a multi-hop controller to adaptively skip redundant transformer layers based on score change rates, achieving up to 28% layer sparsity and 29% latency reduction.
    - Integrates into existing VLA models (e.g., ORION) without retraining, preserving planning quality and safety on the Bench2Drive benchmark.

- [CoC-VLA: Delving into Adversarial Domain Transfer for Explainable Autonomous Driving via Chain-of-Causality Visual-Language-Action Model](https://arxiv.org/abs/2511.19914)
  - Dapeng Zhang, Fei Shen, Rui Zhao, Yinda Chen, Peng Zhi, Chenyang Li, Rui Zhou, Qingguo Zhou
  - Publish Date: 2025.11.25
  - Task: End-to-End
  - Summary：
    - Proposes CoC-VLA, a VLM-guided, end-to-end adversarial transfer framework for autonomous driving that transfers long-tail handling capabilities from simulation to real-world deployment.
    - The framework comprises a teacher VLM, a student VLM, and a discriminator, utilizing a shared Chain-of-Causality Visual-Language Model (CoC VLM) base architecture for chain-of-thought reasoning.
    - Introduces a novel adversarial training strategy with a discriminator to facilitate the transfer of capabilities from simulated to real-world environments.

- [Reasoning-VLA: A Fast and General Vision-Language-Action Reasoning Model for Autonomous Driving](https://arxiv.org/abs/2511.19912)
  - Dapeng Zhang, Zhenlong Yuan, Zhangquan Chen, Chih-Ting Liao, Yinda Chen, Fei Shen, Qingguo Zhou, Tat-Seng Chua
  - Publish Date: 2025.11.25
  - Task: End-to-End
  - Datasets: [Waymo](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/), [KITTI](http://www.cvlibs.net/datasets/kitti/), [Argoverse](https://www.argoverse.org/), [BDD100K](https://opendatalab.org.cn/OpenDataLab/BDD100K), [CARLA](https://carla.org/)
  - Summary：
    - A general and fast Vision-Language-Action (VLA) framework for autonomous driving that uses learnable action queries interacting with reasoning-enhanced features to generate continuous trajectories in parallel.
    - Consolidates eight public autonomous driving datasets into a standardized, Chain-of-Thought reasoning-based format for training.
    - Achieves state-of-the-art performance, superior generalization, and excellent inference speed through supervised learning and reinforcement learning fine-tuning.

- [Map-World: Masked Action planning and Path-Integral World Model for Autonomous Driving](https://arxiv.org/abs/2511.20156)
  - Bin Hu, Zijian Lu, Haicheng Liao, Chengran Yuan, Bin Rao, Yongkang Li, Guofa Li, Zhiyong Cui, Cheng-zhong Xu, Zhenning Li
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2025.11.25
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - MAP-World, a prior-free multi-modal planning framework that couples masked action planning with a path-weighted world model for autonomous driving.
    - The Masked Action Planning (MAP) module treats future ego motion as masked sequence completion, generating diverse, temporally consistent trajectories without anchor libraries or teacher policies.
    - A lightweight world model rolls out future BEV semantics for each candidate, and training uses trajectory probabilities as path weights to learn from the full distribution of plausible futures, achieving state-of-the-art performance on NAVSIM.

- [Percept-WAM: Perception-Enhanced World-Awareness-Action Model for Robust End-to-End Autonomous Driving](https://arxiv.org/abs/2511.19221)
  - Jianhua Han, Meng Tian, Jiangtong Zhu, Fan He, Huixin Zhang, Sitong Guo, Dechang Zhu, Hao Tang, Pei Xu, Yuze Guo, Minzhe Niu, Haojie Zhu, Qichao Dong, Xuechao Yan, Siyuan Dong, Lu Hou, Qingqiu Huang, Xiaosong Jia, Hang Xu
  - Publish Date: 2025.11.24
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Percept-WAM, a perception-enhanced World-Awareness-Action Model that implicitly integrates 2D/3D scene understanding within a single vision-language model (VLM) for robust end-to-end autonomous driving.
    - Introduces World-PV and World-BEV tokens to unify 2D/3D perception tasks, and a grid-conditioned prediction mechanism with IoU-aware scoring and parallel autoregressive decoding for improved stability in long-tail and complex scenarios.
    - Achieves strong performance on perception benchmarks (e.g., 51.7/58.9 mAP on COCO, nuScenes BEV detection) and improves planning performance on nuScenes and NAVSIM, surpassing prior methods like DiffusionDrive.

- [Thinking Ahead: Foresight Intelligence in MLLMs and World Models](https://arxiv.org/abs/2511.18735)
  - Zhantao Gong, Liaoyuan Fan, Qing Guo, Xun Xu, Xulei Yang, Shijie Li
  - Publish Date: 2025.11.24
  - Task: VQA
  - Datasets: [FSU-QA](https://arxiv.org/abs/2511.18735)
  - Summary：
    - Introduces Foresight Intelligence as the capability to anticipate future events and presents FSU-QA, a new Visual Question-Answering dataset designed to evaluate this ability.
    - Conducts a comprehensive study showing current Vision-Language Models struggle with foresight reasoning, and demonstrates FSU-QA can effectively enhance this capability through fine-tuning.

- [GuideFlow: Constraint-Guided Flow Matching for Planning in End-to-End Autonomous Driving](https://arxiv.org/abs/2511.18729)
  - Lin Liu, Caiyan Jia, Guanyi Yu, Ziying Song, JunQiao Li, Feiyang Jia, Peiliang Wu, Xiaoshuai Hao, Yandan Luo
  - Publish Date: 2025.11.24
  - Code: [GuideFlow](https://github.com/liulin815/GuideFlow)
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/), [NuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim), [ADV-NuScenes]()
  - Summary：
    - GuideFlow, a novel planning framework for End-to-End Autonomous Driving that leverages Constrained Flow Matching to explicitly model the flow matching process, mitigating multimodal trajectory mode collapse.
    - The framework directly enforces explicit constraints within the flow matching generation process and unifies training with an Energy-Based Model (EBM) to robustly satisfy physical constraints.
    - GuideFlow parameterizes driving aggressiveness as a control signal during generation, enabling precise manipulation of trajectory style, and achieves state-of-the-art results on benchmarks like NavSim.

- [QuickLAP: Quick Language-Action Preference Learning for Autonomous Driving Agents](https://arxiv.org/abs/2511.17855)
  - Jordan Abi Nader, David Lee, Nathaniel Dennler, Andreea Bobu
  - Publisher: MIT-CLEAR-Lab
  - Publish Date: 2025.11.22
  - Code: [QuickLAP](https://github.com/MIT-CLEAR-Lab/QuickLAP)
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - QuickLAP, a Bayesian framework that fuses physical and language feedback to infer reward functions in real time for autonomous driving agents.
    - The method uses LLMs to extract reward feature attention masks from language, integrating them with physical corrections via a closed-form update rule for fast, robust reward learning.
    - In a semi-autonomous driving simulator, QuickLAP reduces reward learning error by over 70% compared to baselines and is preferred by users for understandability and collaborative behavior.

- [LiSTAR: Ray-Centric World Models for 4D LiDAR Sequences in Autonomous Driving](https://arxiv.org/abs/2511.16049)
  - Pei Liu, Songtao Wang, Lang Zhang, Xingyue Peng, Yuandong Lyu, Jiaxin Deng, Songxin Lu, Weiliang Ma, Xueyang Zhang, Yifei Zhan, XianPeng Lang, Jun Ma
  - Publish Date: 2025.11.20
  - Project Page: [LiSTAR](https://ocean-luna.github.io/LiSTAR.gitub.io)
  - Task: Prediction
  - Datasets: [Waymo](https://waymo.com/open)
  - Summary：
    - LiSTAR, a novel generative world model for synthesizing high-fidelity and controllable 4D LiDAR data, operating directly on the sensor's native geometry.
    - Introduces a Hybrid-Cylindrical-Spherical (HCS) representation to preserve data fidelity and a Spatio-Temporal Attention with Ray-Centric Transformer (START) for robust temporal coherence.
    - Proposes a 4D point cloud-aligned voxel layout and a discrete Masked Generative START (MaskSTART) framework for efficient, high-resolution, and layout-guided compositional generation.

- [Is Your VLM for Autonomous Driving Safety-Ready? A Comprehensive Benchmark for Evaluating External and In-Cabin Risks](https://arxiv.org/abs/2511.14592)
  - Xianhui Meng, Yuchen Zhang, Zhijian Huang, Zheng Lu, Ziling Ji, Yaoyao Yin, Hongyuan Zhang, Guangfeng Jiang, Yandan Lin, Long Chen, Hangjun Ye, Li Zhang, Jun Liu, Xiaoshuai Hao
  - Publish Date: 2025.11.18
  - Task: VQA
  - Datasets: [DSBench](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces DSBench, the first comprehensive Driving Safety Benchmark to assess a Vision-Language Model's (VLM) awareness of both external environmental risks and in-cabin driving behavior safety in a unified manner.
    - The benchmark covers 10 key categories and 28 sub-categories, revealing significant performance degradation of VLMs in complex safety-critical situations.
    - Constructs a large dataset of 98K safety-focused instances, showing that fine-tuning on this data significantly enhances VLM safety performance for autonomous driving.

- [Enhancing End-to-End Autonomous Driving with Risk Semantic Distillaion from VLM](https://arxiv.org/abs/2511.14499)
  - Jack Qin, Zhitao Wang, Yinan Zheng, Keyu Chen, Yang Zhou, Yuanxin Zhong, Siyuan Cheng
  - Publish Date: 2025.11.18
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - Introduces Risk Semantic Distillation (RSD), a framework that leverages Vision-Language Models (VLMs) to enhance End-to-End Autonomous Driving backbones by providing risk attention for key objects to improve generalization.
    - Proposes RiskHead, a plug-in module that distills causal risk estimates from VLMs into Bird's-Eye-View (BEV) features to generate interpretable risk-attention maps, enabling richer spatial and risk representations.
    - Demonstrates significant improvements in perception and planning on the Bench2Drive benchmark by aligning BEV features with human-like risk-aware driving behavior for complex and dynamic environments.

- [Enhancing LLM-based Autonomous Driving with Modular Traffic Light and Sign Recognition](https://arxiv.org/abs/2511.14391)
  - Fabian Schmidt, Noushiq Mohammed Kayilan Abdul Nazar, Markus Enzweiler, Abhinav Valada
  - Publisher: University of Stuttgart, Esslingen University of Applied Sciences
  - Publish Date: 2025.11.18
  - Code: [TLS-Assist](https://github.com/iis-esslingen/TLS-Assist)
  - Task: Planning
  - Datasets: [LangAuto](https://github.com/wayveai/LangAuto)
  - Summary：
    - Introduces TLS-Assist, a modular redundancy layer that augments LLM-based autonomous driving agents with explicit traffic light and sign recognition to enforce traffic rules.
    - The plug-and-play framework converts detections into structured natural language messages injected into the LLM input, supporting both single-view and multi-view camera setups.
    - Demonstrates relative driving performance improvements of up to 14% over LMDrive and 7% over BEVDriver on the LangAuto benchmark in CARLA, while reducing traffic infractions.

- [CorrectAD: A Self-Correcting Agentic System to Improve End-to-end Planning in Autonomous Driving](https://arxiv.org/abs/2511.13297)
  - Enhui Ma, Lijun Zhou, Tao Tang, Jiahuan Zhang, Junpeng Jiang, Zhan Zhang, Dong Han, Kun Zhan, Xueyang Zhang, XianPeng Lang, Haiyang Sun, Xia Zhou, Di Lin, Kaicheng Yu
  - Publish Date: 2025.11.17
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes CorrectAD, a self-correcting agentic system to improve end-to-end planning by addressing the long-tail problem of rare, safety-critical failures.
    - Introduces a PM-Agent to formulate data requirements and DriveSora, a generative model to create spatiotemporally consistent videos aligned with 3D layouts for data simulation.
    - The model-agnostic pipeline corrects a significant portion of failure cases, reducing collision rates by 39% on nuScenes and 27% on an in-house dataset.

- [VLMs Guided Interpretable Decision Making for Autonomous Driving](https://arxiv.org/abs/2511.13881)
  - Xin Hu, Taotao Jing, Renran Tian, Zhengming Ding
  - Publish Date: 2025.11.17
  - Task: Planning
  - Summary：
    - Proposes a new approach that shifts the role of Vision-Language Models (VLMs) from direct decision generators to semantic enhancers for more reliable and interpretable autonomous driving.
    - Introduces a multi-modal interactive architecture that fuses visual and linguistic features for accurate decision-making and textual explanations, along with a post-hoc refinement module using VLMs to enhance prediction reliability.
    - Demonstrates state-of-the-art performance on two autonomous driving benchmarks, offering a promising direction for integrating VLMs into reliable AD systems.

- [Prompt-Driven Domain Adaptation for End-to-End Autonomous Driving via In-Context RL](https://arxiv.org/abs/2511.12755)
  - Aleesha Khurram, Amir Moeini, Shangtong Zhang, Rohan Chandra
  - Publish Date: 2025.11.16
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes a few-shot prompt-driven domain adaptation method for closed-loop autonomous driving using in-context reinforcement learning (ICRL), requiring no model updates or additional data collection in the target domain.
    - Extends prompt-driven DA to closed-loop driving by using general trajectories observed during inference, advancing beyond prior methods limited to perception tasks.
    - Experiments in CARLA show ICRL yields safer, more efficient, and more comfortable driving policies in adverse weather compared to state-of-the-art prompt-driven DA baselines.

- [Are LLMs The Way Forward? A Case Study on LLM-Guided Reinforcement Learning for Decentralized Autonomous Driving](https://arxiv.org/abs/2511.12751)
  - Timur Anvar, Jeffrey Chen, Yuyan Wang, Rohan Chandra
  - Publish Date: 2025.11.16
  - Task: Planning
  - Summary：
    - Investigates whether small, locally deployed LLMs (< 14B parameters) can support autonomous highway driving through reward shaping for RL, rather than direct control.
    - Presents a case study comparing RL-only, LLM-only, and hybrid LLM-RL approaches for decentralized autonomous driving in complex scenarios like dense highways and merges.
    - Finds hybrid approaches fall between RL-only (moderate success) and LLM-only (high success but poor efficiency), with LLM-influenced methods showing a systematic conservative bias and model-dependent variability.

- [VLA-R: Vision-Language Action Retrieval toward Open-World End-to-End Autonomous Driving](https://arxiv.org/abs/2511.12405)
  - Hyunki Seong, Seongwoo Moon, Hojin Ahn, Jehun Kang, David Hyunchul Shim
  - Publish Date: 2025.11.16
  - Task: End-to-End
  - Summary：
    - VLA-R, an open-world end-to-end autonomous driving framework that integrates open-world perception with a novel vision-action retrieval paradigm.
    - Leverages a frozen vision-language model for open-world detection/segmentation and a Q-Former bottleneck to bridge perception and action domains.
    - Introduces a vision-action contrastive learning scheme to align vision-language and action embeddings for effective open-world reasoning and action retrieval.

- [FLAD: Federated Learning for LLM-based Autonomous Driving in Vehicle-Edge-Cloud Networks](https://arxiv.org/abs/2511.09025)
  - Tianao Xiang, Mingjian Zhi, Yuanguo Bi, Lin Cai, Yuhao Chen
  - Publisher: University of Victoria, University of Toronto
  - Publish Date: 2025.11.12
  - Task: End-to-End
  - Summary：
    - FLAD, a Federated Learning framework for LLM-based Autonomous Driving, designed to address challenges of high computation/transmission costs and data privacy in collaborative model training.
    - Introduces a cloud-edge-vehicle collaborative architecture, an intelligent parallelized training with communication scheduling, and a knowledge distillation method to personalize LLMs for heterogeneous edge data.
    - Prototyped on a testbed with NVIDIA Jetsons, demonstrating efficient use of distributed vehicular resources and superior end-to-end AD performance.

- [A Low-Rank Method for Vision Language Model Hallucination Mitigation in Autonomous Driving](https://arxiv.org/abs/2511.06496)
  - Keke Long, Jiacheng Guo, Tianyun Zhang, Hongkai Yu, Xiaopeng Li
  - Publish Date: 2025.11.09
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes a self-contained low-rank method to automatically rank multiple VLM-generated captions by hallucination level using only the captions, without external references or model access.
    - Constructs a sentence-embedding matrix, decomposes it into low-rank consensus and sparse residual, and uses residual magnitude to select the most hallucination-free caption.
    - Achieves 87% selection accuracy on nuScenes, improves over baselines, shows strong correlation with human judgment, and reduces inference time by 51-67% for real-time application.

- [VLDrive: Vision-Augmented Lightweight MLLMs for Efficient Language-grounded Autonomous Driving](https://arxiv.org/abs/2511.06256)
  - Ruifei Zhang, Wei Zhang, Xiao Tan, Sibei Yang, Xiang Wan, Xiaonan Luo, Guanbin Li
  - Publish Date: 2025.11.09
  - Code: [VLDrive](https://github.com/ReaFly/VLDrive)
  - Task: End-to-End
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - VLDrive, a novel lightweight MLLM architecture for language-grounded autonomous driving, featuring enhanced vision components to address limitations in visual representation.
    - It introduces compact visual tokens via cycle-consistent dynamic visual pruning and memory-enhanced feature aggregation, and a distance-decoupled instruction attention mechanism for improved visual-linguistic learning.
    - Achieves state-of-the-art driving performance in CARLA simulator while reducing parameters by 81% (from 7B to 1.3B), with substantial improvements in driving scores across various distances.

- [AdaDrive: Self-Adaptive Slow-Fast System for Language-Grounded Autonomous Driving](https://arxiv.org/abs/2511.06253)
  - Ruifei Zhang, Junlin Xie, Wei Zhang, Weikai Chen, Xiao Tan, Xiang Wan, Guanbin Li
  - Publish Date: 2025.11.09
  - Code: [AdaDrive](https://github.com/ReaFly/AdaDrive)
  - Task: Planning
  - Summary：
    - AdaDrive, an adaptively collaborative slow-fast framework that optimally determines when and how LLMs contribute to decision-making for language-grounded autonomous driving.
    - Introduces an adaptive activation loss to dynamically invoke the LLM only in complex scenarios and an adaptive fusion strategy to modulate a continuous, scaled LLM influence based on scene complexity.

- [SAFe-Copilot: Unified Shared Autonomy Framework](https://arxiv.org/abs/2511.04664)
  - Phat Nguyen, Erfan Aasi, Shiva Sreeram, Guy Rosman, Andrew Silva, Sertac Karaman, Daniela Rus
  - Publisher: Massachusetts Institute of Technology
  - Publish Date: 2025.11.06
  - Task: Planning
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - A unified shared autonomy framework that integrates human input and autonomous planners at a high level of abstraction using Vision Language Models (VLMs) to infer driver intent.
    - The framework synthesizes coherent strategies to mediate between human and autonomous control, achieving strong alignment in human-subject surveys and improved performance on the Bench2Drive benchmark.

- [Dynamic Model Selection for Trajectory Prediction via Pairwise Ranking and Meta-Features](https://arxiv.org/abs/2511.00126)
  - Lu Bowen
  - Publish Date: 2025.10.31
  - Task: Prediction
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - Proposes a dynamic multi-expert gating framework that adaptively selects the most reliable trajectory predictor among a physics-informed LSTM, a Transformer, and a fine-tuned GameFormer on a per-sample basis.
    - Formulates trajectory expert selection as a pairwise-ranking problem over internal model signals (meta-features), optimizing decision quality without requiring post-hoc calibration.
    - Evaluated on nuPlan-mini, the LLM-enhanced tri-expert gate achieves a 9.5% reduction in Final Displacement Error over GameFormer and demonstrates consistent improvements in open-loop simulations.

- [Token Is All You Need: Cognitive Planning through Belief-Intent Co-Evolution](https://arxiv.org/abs/2511.05540)
  - Shiyao Sang
  - Publish Date: 2025.10.30
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - Proposes that effective planning arises from the co-evolution of belief and intent within a minimal set of semantically rich tokens, challenging the need for exhaustive scene modeling.
    - Demonstrates that sparse intent tokens achieve strong performance, and conditioning trajectory decoding on predicted future tokens yields a 21.6% improvement in ADE, showing performance emerges from cognitive planning.
    - Observes the emergence of cognitive consistency and temporal fuzziness through training, establishing a new paradigm where intelligence lies in the tokenized duality of belief and intent.

- [Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail](https://arxiv.org/abs/2511.00088)
  - Yan Wang, Wenjie Luo, Junjie Bai, Yulong Cao, Tong Che, Ke Chen, Yuxiao Chen, Jenna Diamond, Yifan Ding, Wenhao Ding, Liang Feng, Greg Heinrich, Jack Huang, Peter Karkus, Boyi Li, Pinyi Li, Tsung-Yi Lin, Dongran Liu, Ming-Yu Liu, Langechuan Liu, Zhijian Liu, Jason Lu, Yunxiang Mao, Pavlo Molchanov, Lindsey Pavao, Zhenghao Peng, Mike Ranzinger, Ed Schmerling, Shida Shen, Yunfei Shi, Sarah Tariq, Ran Tian, Tilman Wekel, Xinshuo Weng, Tianjun Xiao, Eric Yang, Xiaodong Yang, Yurong You, Xiaohui Zeng, Wenyuan Zhang, Boris Ivanovic, Marco Pavone
  - Publisher: NVIDIA
  - Publish Date: 2025.10.30
  - Code: [Alpamayo-R1](https://github.com/NVlabs/alpamayo)
  - Task: Planning
  - Summary：
    - Alpamayo-R1 (AR1) is a vision-language-action model (VLA) that integrates Chain of Causation reasoning with trajectory planning for complex, long-tail driving scenarios.
    - It introduces the Chain of Causation (CoC) dataset, built via a hybrid auto-labeling and human-in-the-loop pipeline, and a modular architecture combining a reasoning VLM with a diffusion-based trajectory decoder.
    - The model uses a multi-stage training strategy with supervised fine-tuning and reinforcement learning, achieving improved planning accuracy and safety in simulation and real-time on-vehicle deployment.

- [Beyond Imitation: Constraint-Aware Trajectory Generation with Flow Matching For End-to-End Autonomous Driving](https://arxiv.org/abs/2510.26292)
  - Lin Liu, Guanyi Yu, Ziying Song, Junqiao Li, Caiyan Jia, Feiyang Jia, Peiliang Wu, Yandan Luo
  - Publish Date: 2025.10.30
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes CATG, a novel planning framework leveraging Constrained Flow Matching to address mode collapse in imitation learning and integrate safety/kinematic constraints directly into generation.
    - Explicitly imposes constraints within the flow matching process and parameterizes driving aggressiveness as a control signal for trajectory style manipulation.
    - Achieved 2nd place on the NavSim v2 challenge with an EPDMS score of 51.31 and received the Innovation Award.

- [Enhancing Vision-Language Models for Autonomous Driving through Task-Specific Prompting and Spatial Reasoning](https://arxiv.org/abs/2510.24152)
  - Aodi Wu, Xubo Luo
  - Publisher: University of Chinese Academy of Sciences, Central South University
  - Publish Date: 2025.10.28
  - Code: [UCAS-CSU-phase2](https://github.com/wuaodi/UCAS-CSU-phase2)
  - Task: VQA
  - Datasets: RoboSense Challenge
  - Summary：
    - A systematic framework for autonomous driving scene understanding, built on a Mixture-of-Prompts router, task-specific prompts with spatial reasoning, a visual assembly module, and optimized inference parameters.
    - Implemented on Qwen2.5-VL-72B, achieving 70.87% accuracy on clean data and 72.85% on corrupted data in the RoboSense Challenge at IROS 2025.

- [Towards Physics-informed Spatial Intelligence with Human Priors: An Autonomous Driving Pilot Study](https://arxiv.org/abs/2510.21160)
  - Guanlin Wu, Boyan Su, Yang Zhao, Pu Wang, Yichen Lin, Hao Frank Yang
  - Publish Date: 2025.10.24
  - Task: Perception
  - Datasets: [SIGBench](https://arxiv.org/abs/2510.21160)
  - Summary：
    - Introduces Spatial Intelligence Grid (SIG), a structured, grid-based schema to explicitly encode object layouts, relations, and physically grounded priors for foundation-model reasoning in autonomous driving.
    - Derives SIG-informed evaluation metrics to quantify a model's intrinsic Visual-Spatial Intelligence (VSI), separating spatial capability from language priors.
    - Releases SIGBench, a benchmark of 1.4K driving frames annotated with ground-truth SIG labels and human gaze traces to support VSI tasks.

- [Addressing Corner Cases in Autonomous Driving: A World Model-based Approach with Mixture of Experts and LLMs](https://arxiv.org/abs/2510.21867)
  - Haicheng Liao, Bonan Wang, Junxian Yang, Chengyue Wang, Zhengbin He, Guohui Zhang, Chengzhong Xu, Zhenning Li
  - Publish Date: 2025.10.23
  - Task: Prediction
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NGSIM](https://ops.fhwa.dot.gov/trafficanalysistools/ngsim.htm), [HighD](https://www.highd-dataset.com/), [MoCAD](https://mocad-dataset.github.io/)
  - Summary：
    - WM-MoE, a world model-based motion forecasting framework unifying perception, memory, and decision-making to address high-risk corner-case scenarios.
    - Leverages LLMs with a lightweight temporal tokenizer for long-horizon reasoning and introduces a Mixture-of-Experts (MoE) to decompose complex corner cases.
    - Introduces the nuScenes-corner benchmark and shows state-of-the-art performance across multiple datasets under corner-case and data-missing conditions.

- [Rethinking Driving World Model as Synthetic Data Generator for Perception Tasks](https://arxiv.org/abs/2510.19195)
  - Kai Zeng, Zhanqian Wu, Kaixin Xiong, Xiaobao Wei, Xiangyu Guo, Zhenxin Zhu, Kalok Ho, Lijun Zhou, Bohan Zeng, Ming Lu, Haiyang Sun, Bing Wang, Guang Chen, Hangjun Ye, Wentao Zhang
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2025.10.22
  - Project Page: [Dream4Drive](https://wm-research.github.io/Dream4Drive/)
  - Code: [Dream4Drive](https://github.com/wm-research/Dream4Drive)
  - Task: Perception
  - Datasets: [DriveObj3D](https://github.com/wm-research/Dream4Drive)
  - Summary：
    - Introduces Dream4Drive, a synthetic data generation framework that decomposes videos into 3D-aware guidance maps and renders 3D assets to produce edited, multi-view photorealistic videos for training perception models.
    - Enables scalable generation of multi-view corner cases to significantly boost corner case perception in autonomous driving.
    - Contributes a large-scale 3D asset dataset, DriveObj3D, covering typical driving scenario categories to enable diverse 3D-aware video editing.

- [OmniNWM: Omniscient Driving Navigation World Models](https://arxiv.org/abs/2510.18313)
  - Bohan Li, Zhuang Ma, Dalong Du, Baorui Peng, Zhujin Liang, Zhenqiang Liu, Chao Ma, Yueming Jin, Hao Zhao, Wenjun Zeng, Xin Jin
  - Publisher: Tsinghua University, Shanghai AI Laboratory, University of Chinese Academy of Sciences, Shanghai Jiao Tong University
  - Publish Date: 2025.10.21
  - Project Page: [OmniNWM](https://arlo0o.github.io/OmniNWM/)
  - Task: Navigation
  - Summary：
    - OmniNWM, an omniscient panoramic navigation world model that addresses state, action, and reward dimensions within a unified framework for autonomous driving.
    - It jointly generates panoramic videos of RGB, semantics, metric depth, and 3D occupancy, with a flexible forcing strategy for long-horizon auto-regressive generation.
    - Introduces a normalized panoramic Plucker ray-map for precise trajectory control and leverages generated 3D occupancy to define rule-based dense rewards for driving compliance and safety.

- [Robust Driving QA through Metadata-Grounded Context and Task-Specific Prompts](https://arxiv.org/abs/2510.19001)
  - Seungjun Yu, Junsung Park, Youngsun Lim, Hyunjung Shim
  - Publish Date: 2025.10.21
  - Task: VQA
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - A two-phase vision-language QA system for autonomous driving that answers high-level perception, prediction, and planning questions using a large multimodal LLM.
    - The system conditions the model on multi-camera inputs, temporal history, and chain-of-thought prompts, enhanced by a self-consistency ensemble for reliability.
    - Phase-2 augments prompts with scene metadata and task-specific instructions, significantly improving accuracy and demonstrating robustness under severe visual corruption.

- [SAVANT: Semantic Analysis with Vision-Augmented Anomaly deTection](https://arxiv.org/abs/2510.18034)
  - Roberto Brusnicki, David Pop, Yuan Gao, Mattia Piccinini, Johannes Betz
  - Publish Date: 2025.10.20
  - Task: Perception
  - Summary：
    - Introduces SAVANT, a structured reasoning framework for detecting anomalous driving scenarios through layered scene analysis and a two-phase pipeline of structured scene description extraction and multi-modal evaluation.
    - Achieves high accuracy and recall on real-world driving scenarios, enabling a fine-tuned 7B open-source model to surpass proprietary models while enabling local, low-cost deployment.
    - Addresses data scarcity by automatically labeling over 9,640 real-world images with high accuracy, providing a practical path for reliable semantic monitoring in autonomous systems.

- [SimpleVSF: VLM-Scoring Fusion for Trajectory Prediction of End-to-End Autonomous Driving](https://arxiv.org/abs/2510.17191)
  - Peiru Zheng, Yun Zhao, Zhan Gong, Hong Zhu, Shaohua Wu
  - Publish Date: 2025.10.20
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - SimpleVSF, a novel framework that enhances end-to-end planning by leveraging the cognitive capabilities of Vision-Language Models (VLMs) and advanced trajectory fusion techniques.
    - Utilizes conventional scorers and novel VLM-enhanced scorers, with a robust weight fusioner for quantitative aggregation and a VLM-based fusioner for qualitative, context-aware decision-making.
    - The leading approach in the ICCV 2025 NAVSIM v2 End-to-End Driving Challenge, demonstrating state-of-the-art performance in safety, comfort, and efficiency.

- [DiffVLA++: Bridging Cognitive Reasoning and End-to-End Driving through Metric-Guided Alignment](https://arxiv.org/abs/2510.17148)
  - Yu Gao, Anqing Jiang, Yiru Wang, Wang Jijun, Hao Jiang, Zhigang Sun, Heng Yuwen, Wang Shuo, Hao Zhao, Sun Hao
  - Publish Date: 2025.10.20
  - Task: End-to-End
  - Summary：
    - DiffVLA++, an enhanced autonomous driving framework that bridges cognitive reasoning and end-to-end planning through metric-guided alignment.
    - Introduces a VLA module for semantically grounded trajectories, an E2E module for physical feasibility, and a metric-guided trajectory scorer to align their outputs.
    - Achieves an EPDMS of 49.12 on the ICCV 2025 Autonomous Grand Challenge leaderboard.

- [Vision-Centric 4D Occupancy Forecasting and Planning via Implicit Residual World Models](https://arxiv.org/abs/2510.16729)
  - Jianbiao Mei, Yu Yang, Xuemeng Yang, Licheng Wen, Jiajun Lv, Botian Shi, Yong Liu
  - Publish Date: 2025.10.19
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes IR-WM, an Implicit Residual World Model that focuses on modeling the current state and evolution of the world for vision-centric autonomous driving, avoiding full scene reconstruction.
    - Introduces a residual prediction approach using BEV features as a temporal prior and an alignment module to mitigate error accumulation over time.
    - Demonstrates that implicit future states from world models improve planning accuracy, achieving top performance on nuScenes for 4D occupancy forecasting and trajectory planning.

- [Advancing Off-Road Autonomous Driving: The Large-Scale ORAD-3D Dataset and Comprehensive Benchmarks](https://arxiv.org/abs/2510.16500)
  - Chen Min, Jilin Mei, Heng Zhai, Shuai Wang, Tong Sun, Fanjie Kong, Haoyang Li, Fangyuan Mao, Fuyang Liu, Shuo Wang, Yiming Nie, Qi Zhu, Liang Xiao, Dawei Zhao, Yu Hu
  - Publish Date: 2025.10.18
  - Code: [ORAD-3D](https://github.com/chaytonmin/ORAD-3D)
  - Task: Generation
  - Datasets: [ORAD-3D](https://github.com/chaytonmin/ORAD-3D)
  - Summary：
    - Presents ORAD-3D, the largest dataset for off-road autonomous driving, covering diverse terrains, weather conditions, and illumination levels.
    - Establishes a comprehensive benchmark suite for five fundamental tasks: 2D free-space detection, 3D occupancy prediction, path planning, vision-language model-driven driving, and world modeling for off-road environments.

- [VDRive: Leveraging Reinforced VLA and Diffusion Policy for End-to-end Autonomous Driving](https://arxiv.org/abs/2510.15446)
  - Ziang Guo, Zufeng Zhang
  - Publish Date: 2025.10.17
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - VDRive, a novel pipeline for end-to-end autonomous driving that models state-action mapping for interpretable and robust decision making.
    - Combines a Vision Language Action Model (VLA) for contextual state understanding with a generative diffusion policy-based action head for geometric action generation.
    - Employs a reinforcement learning fine-tuning pipeline with an actor-critic framework, achieving state-of-the-art performance on Bench2Drive and nuScenes benchmarks.

- [DriveCritic: Towards Context-Aware, Human-Aligned Evaluation for Autonomous Driving with Vision-Language Models](https://arxiv.org/abs/2510.13108)
  - Jingyu Song, Zhenxin Li, Shiyi Lan, Xinglong Sun, Nadine Chang, Maying Shen, Joshua Chen, Katherine A. Skinner, Jose M. Alvarez
  - Publish Date: 2025.10.15
  - Task: Planning
  - Summary：
    - Introduces DriveCritic, a novel framework for context-aware, human-aligned evaluation of autonomous driving planners, featuring a curated dataset of challenging scenarios annotated with human preferences and a Vision-Language Model (VLM) based evaluator.
    - The DriveCritic model is fine-tuned using a two-stage supervised and reinforcement learning pipeline to adjudicate between trajectory pairs by integrating visual and symbolic context, significantly outperforming existing metrics in matching human preferences.

- [DriveVLA-W0: World Models Amplify Data Scaling Law in Autonomous Driving](https://arxiv.org/abs/2510.12796)
  - Yingyan Li, Shuyao Shang, Weisong Liu, Bing Zhan, Haochen Wang, Yuqi Wang, Yuntao Chen, Xiaoman Wang, Yasong An, Chufeng Tang, Lu Hou, Lue Fan, Zhaoxiang Zhang
  - Publish Date: 2025.10.14
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Proposes DriveVLA-W0, a training paradigm using world modeling to predict future images, providing dense self-supervised signals to learn driving environment dynamics.
    - Introduces a lightweight action expert for real-time inference, built on representations learned from world modeling.
    - Demonstrates significant performance gains over baselines and shows the approach amplifies the data scaling law, with accelerating gains as training dataset size increases.

- [CoIRL-AD: Collaborative-Competitive Imitation-Reinforcement Learning in Latent World Models for Autonomous Driving](https://arxiv.org/abs/2510.12560)
  - Xiaoji Zheng, Ziyuan Yang, Yanhao Chen, Yuhang Peng, Yuanrong Tang, Gengyuan Liu, Bokui Chen, Jiangtao Gong
  - Publish Date: 2025.10.14
  - Code: [CoIRL-AD](https://github.com/SEU-zxj/CoIRL-AD)
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes CoIRL-AD, a competitive dual-policy framework that enables IL and RL agents to interact during training, moving beyond the conventional two-stage paradigm.
    - Introduces a competition-based mechanism to facilitate knowledge exchange while preventing gradient conflicts.
    - Experiments show an 18% reduction in collision rate compared to baselines, with stronger generalization and improved performance on long-tail scenarios.

- [Flow Matching-Based Autonomous Driving Planning with Advanced Interactive Behavior Modeling](https://arxiv.org/abs/2510.11083)
  - Tianyi Tan, Yinan Zheng, Ruiming Liang, Zexu Wang, Kexin Zheng, Jinliang Zheng, Jianxiong Li, Xianyuan Zhan, Jingjing Liu
  - Publish Date: 2025.10.13
  - Code:[Flow-Planner](https://github.com/DiffusionAD/Flow-Planner)
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan), [interPlan](https://github.com/autonomousvision/interplan)
  - Summary：
    - Proposes Flow Planner, a framework for autonomous driving planning that addresses modeling interactive behaviors through innovations in data modeling, architecture, and learning.
    - Introduces fine-grained trajectory tokenization and a specialized architecture for efficient temporal/spatial fusion to better capture interactive behaviors.
    - Incorporates flow matching with classifier-free guidance for multi-modal behavior generation, dynamically reweighting agent interactions for coherent response strategies.

- [Game-Theoretic Risk-Shaped Reinforcement Learning for Safe Autonomous Driving](https://arxiv.org/abs/2510.10960)
  - Dong Hu, Fenqing Hu, Lidong Yang, Chao Huang
  - Publish Date: 2025.10.13
  - Code: [GTR2L](https://github.com/DanielHu197/GTR2L)
  - Task: Planning
  - Summary：
    - Proposes a novel game-theoretic risk-shaped RL (GTR2L) framework for safe autonomous driving, incorporating a multi-level game-theoretic world model to predict interactive behaviors and risks.
    - Features an adaptive rollout horizon based on predictive uncertainty and an uncertainty-aware barrier mechanism for flexible safety boundary modulation.
    - Demonstrates superior performance in safety-critical scenarios, outperforming state-of-the-art baselines and human drivers in success rate, collision reduction, and efficiency.

- [Align2Act: Instruction-Tuned Models for Human-Aligned Autonomous Driving](https://arxiv.org/abs/2510.10503)
  - Kanishkha Jaisankar, Sunidhi Tandel
  - Publish Date: 2025.10.12
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - Align2Act, a motion planning framework that transforms instruction-tuned LLMs into interpretable planners aligned with human behavior, using structured driving instructions based on human reasoning and traffic rules.
    - The Align2ActChain module guides step-by-step reasoning to produce an interpretable rationale and a safe trajectory, fine-tuned on LLaMA-2-7B with LoRA using the nuPlan dataset.
    - Demonstrates improved planning quality and human-likeness on the real-world nuPlan closed-loop benchmark, with structured reasoning significantly improving performance over baseline LLM planners.

- [LinguaSim: Interactive Multi-Vehicle Testing Scenario Generation via Natural Language Instruction Based on Large Language Models](https://arxiv.org/abs/2510.08046)
  - Qingyuan Shi, Qingwen Meng, Hao Cheng, Qing Xu, Jianqiang Wang
  - Publish Date: 2025.10.09
  - Task: Generation
  - Summary：
    - LinguaSim, an LLM-based framework that converts natural language into realistic, interactive 3D scenarios for autonomous vehicle testing and training, ensuring both dynamic vehicle interactions and faithful alignment between input descriptions and generated scenarios.
    - A feedback calibration module refines generation precision, improving fidelity to user intent and reducing excessive aggressiveness (crash rate from 46.9% to 6.3%).
    - The framework bridges the gap between natural language and closed-loop, interactive simulations, constraining adversarial vehicle behaviors using both the scenario description and the autonomous driving model.

- [GTR-Bench: Evaluating Geo-Temporal Reasoning in Vision-Language Models](https://arxiv.org/abs/2510.07791)
  - Qinghongbing Xie, Zhaoyuan Xia, Feng Zhu, Lijun Gong, Ziyue Li, Rui Zhao, Long Zeng
  - Publish Date: 2025.10.09
  - Code: [GTR-Bench](https://github.com/X-Luffy/GTR-Bench)
  - Task: Evaluation
  - Summary：
    - Introduces GTR-Bench, a novel benchmark for evaluating geographic temporal reasoning of moving targets in a large-scale camera network, requiring perspective switches between maps and videos and joint reasoning across non-overlapping video views.
    - Evaluations show a significant performance gap between state-of-the-art VLMs and human performance on geo-temporal reasoning, revealing key deficiencies in context utilization, temporal forecasting, and map-video alignment.
    - The benchmark provides insights into spatial-temporal intelligence for applications like autonomous driving and embodied AI, with the code and benchmark to be released publicly.

- [CVD-STORM: Cross-View Video Diffusion with Spatial-Temporal Reconstruction Model for Autonomous Driving](https://arxiv.org/abs/2510.07944)
  - Tianrui Zhang, Yichen Liu, Zilin Guo, Yuxin Guo, Jingcheng Ni, Chenjing Ding, Dan Xu, Lewei Lu, Zehuan Wu
  - Publisher: Sensetime
  - Publish Date: 2025.10.09
  - Project Page: [CVD-STORM](https://sensetime-fvg.github.io/CVD-STORM)
  - Task: Generation
  - Summary：
    - CVD-STORM, a cross-view video diffusion model with a spatial-temporal reconstruction VAE for generating long-term, multi-view videos with 4D reconstruction under various control inputs.
    - The approach fine-tunes the VAE with an auxiliary 4D reconstruction task to enhance 3D structure and temporal encoding, then integrates it into the video diffusion process to improve generation quality.
    - The model shows improvements in FID and FVD metrics, and its jointly-trained Gaussian Splatting Decoder reconstructs dynamic scenes for geometric information and scene understanding.

- [Drive&Gen: Co-Evaluating End-to-End Driving and Video Generation Models](https://arxiv.org/abs/2510.06209)
  - Jiahao Wang, Zhenpei Yang, Yijing Bai, Yingwei Li, Yuliang Zou, Bo Sun, Abhijit Kundu, Jose Lezama, Luna Yue Huang, Zehao Zhu, Jyh-Jing Hwang, Dragomir Anguelov, Mingxing Tan, Chiyu Max Jiang
  - Publisher: Google Research, Waymo
  - Publish Date: 2025.10.07
  - Task: Generation
  - Summary：
    - Proposes Drive&Gen, bridging driving models and generative world models to evaluate video realism for E2E planner evaluation using novel statistical measures.
    - Exploits video generation controllability to investigate distribution gaps affecting E2E planner performance and biases.
    - Shows synthetic data from video generation models is a cost-effective alternative to real data, improving E2E model generalization beyond existing Operational Design Domains.

- [Work Zones challenge VLM Trajectory Planning: Toward Mitigation and Robust Autonomous Driving](https://arxiv.org/abs/2510.02803)
  - Yifan Liao, Zhen Sun, Xiaoyun Qiu, Zixiao Zhao, Wenbing Tang, Xinlei He, Xinhu Zheng, Tianwei Zhang, Xinyi Huang, Xingshuo Han
  - Publish Date: 2025.10.03
  - Task: Planning
  - Datasets: [ROADWork](https://github.com/autonomousvision/navsim)
  - Summary：
    - Conducts the first systematic study of Visual Language Models (VLMs) for trajectory planning in work zones, revealing a 68.0% failure rate for mainstream VLMs and identifying 8 common failure patterns.
    - Proposes REACT-Drive, a trajectory planning framework integrating VLMs with Retrieval-Augmented Generation (RAG) to convert prior failures into constraint rules and retrieve similar patterns for guidance.
    - Demonstrates REACT-Drive's effectiveness, reducing average displacement error by ~3x compared to VLM baselines and achieving the lowest inference time (0.58s) in experiments on the ROADWork dataset and 15 real-world work zone scenarios.

- [Nav-EE: Navigation-Guided Early Exiting for Efficient Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2510.01795)
  - Haibo Hu, Lianming Huang, Xinyu Wang, Yufei Cui, Shangyu Wu, Nan Guan, Chun Jason Xue
  - Publish Date: 2025.10.02
  - Code: [Nav-EE](https://anonymous.4open.science/r/Nav-EE-BBC4)
  - Task: Planning
  - Datasets: [CODA](https://github.com/OpenDriveLab/CODA), [Waymo](https://waymo.com/open/), [BOSCH](https://www.bosch-mobility.com/en/solutions/automated-driving/)
  - Summary：
    - Proposes Nav-EE, a navigation-guided early-exit framework for Vision-Language Models (VLMs) in autonomous driving, which precomputes task-specific exit layers offline and applies them dynamically online based on navigation priors.
    - Achieves accuracy comparable to full inference while reducing latency by up to 63.9%, with real-vehicle integration demonstrating reduced inference latency from 600ms to 300ms.

- [Strategic Fusion of Vision Language Models: Shapley-Credited Context-Aware Dawid-Skene for Multi-Label Tasks in Autonomous Driving](https://arxiv.org/abs/2510.01126)
  - Yuxiang Feng, Keyang Zhang, Hassane Ouchouid, Ashwil Kaniamparambil, Ioannis Souflas, Panagiotis Angeloudis
  - Publisher: Imperial College London
  - Publish Date: 2025.10.01
  - Task: Perception, Reasoning
  - Datasets: [HDD](https://usa.honda-ri.com/hdd)
  - Summary：
    - Presents a game-theoretic fusion method, Shapley-credited Context-Aware Dawid-Skene with Agreement, for multi-label understanding of dashcam video to address VLM hallucination in AV pipelines.
    - Curates a specialized dataset of 1,000 real-world dashcam clips with structured annotations using an automatic pipeline that fuses HDD ground truth, vehicle kinematics, and object tracking.
    - The method achieves significant improvements over single models, including a 23% reduction in Hamming distance and over 47% improvement in F1 scores, providing a calibrated and robust decision-support component.

- [NuRisk: A Visual Question Answering Dataset for Agent-Level Risk Assessment in Autonomous Driving](https://arxiv.org/abs/2509.25944)
  - Yuan Gao, Mattia Piccinini, Roberto Brusnicki, Yuchen Zhang, Johannes Betz
  - Publisher: Technical University of Munich
  - Publish Date: 2025.09.30
  - Task: VQA
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Waymo](https://waymo.com/open/), [CommonRoad](https://commonroad.in.tum.de/)
  - Summary：
    - Proposes NuRisk, a comprehensive Visual Question Answering (VQA) dataset for agent-level risk assessment in autonomous driving, built on real-world data from nuScenes and Waymo and supplemented with safety-critical scenarios from the CommonRoad simulator.
    - The dataset provides Bird-Eye-View (BEV) based sequential images with quantitative, agent-level risk annotations, designed to enable and benchmark spatio-temporal reasoning.
    - Benchmarks show standard VLMs struggle with explicit spatio-temporal reasoning on this task, while a fine-tuned 7B VLM agent improves accuracy and reduces latency, establishing NuRisk as a critical benchmark for advancing reasoning in autonomous driving.

- [FuncPoison: Poisoning Function Library to Hijack Multi-agent Autonomous Driving Systems](https://arxiv.org/abs/2509.24408)
  - Yuzhen Long, Songze Li
  - Publisher: University of California, Los Angeles
  - Publish Date: 2025.09.29
  - Task: Planning
  - Summary：
    - Introduces FuncPoison, a novel poisoning-based attack that targets the shared function library in LLM-driven multi-agent autonomous driving systems to manipulate agent behavior.
    - Exploits weaknesses in text-based tool selection and standardized command formats to inject malicious tools, causing cascading errors that degrade system trajectory accuracy.
    - Demonstrates the attack's effectiveness in evading defenses and highlights the function library as a critical, under-explored attack surface for system reliability.

- [Less is More: Lean yet Powerful Vision-Language Model for Autonomous Driving](https://arxiv.org/abs/2510.00060)
  - Sheng Yang, Tong Zhan, Guancheng Chen, Yanfeng Lu, Jian Wang
  - Publish Date: 2025.09.29
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces Max-V1, a novel one-stage end-to-end autonomous driving framework that reconceptualizes driving as a generalized language and formulates trajectory planning as next waypoint prediction.
    - Proposes a single-pass generation paradigm leveraging a Vision-Language Model (VLM) for direct trajectory prediction from front-view camera input, supervised by a principled strategy from statistical modeling.
    - Achieves state-of-the-art performance on nuScenes with over 30% improvement, demonstrating strong generalization and cross-vehicle robustness through imitation learning on large-scale expert demonstrations.

- [Learning to Sample: Reinforcement Learning-Guided Sampling for Autonomous Vehicle Motion Planning](https://arxiv.org/abs/2509.24313)
  - Korbinian Moller, Roland Stroop, Mattia Piccinini, Alexander Langmann, Johannes Betz
  - Publisher: Technical University of Munich (TUM)
  - Publish Date: 2025.09.29
  - Code: [Learning-to-Sample](https://github.com/TUM-AVS/Learning-to-Sample)
  - Task: Planning
  - Datasets: [CommonRoad](https://commonroad.in.tum.de/)
  - Summary：
    - A hybrid framework for sampling-based motion planning that uses a reinforcement learning agent to guide sampling toward promising regions of the action space, while keeping trajectory generation and evaluation analytical and verifiable.
    - Integrates the RL sampler with a world model based on a decodable deep set encoder to handle variable numbers of traffic participants and reconstructable latent representations.
    - Evaluated in CommonRoad, showing up to 99% fewer required samples and 84% runtime reduction while maintaining planning success and collision-free rates.

- [Preventing Robotic Jailbreaking via Multimodal Domain Adaptation](https://arxiv.org/abs/2509.23281)
  - Francesco Marchiori, Rohan Sinha, Christopher Agia, Alexander Robey, George J. Pappas, Mauro Conti, Marco Pavone
  - Publisher: University of Padua, Stanford University, University of Pennsylvania
  - Publish Date: 2025.09.27
  - Project Page: [J-DAPT](https://j-dapt.github.io)
  - Task: Planning
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces J-DAPT, a lightweight framework for multimodal jailbreak detection in robotic environments using attention-based fusion and domain adaptation.
    - Integrates textual and visual embeddings to capture semantic intent and environmental grounding, aligning general-purpose jailbreak data with domain-specific references.
    - Evaluations across autonomous driving, maritime robotics, and quadruped navigation show J-DAPT boosts detection accuracy to nearly 100% with minimal overhead.

- [BEV-VLM: Trajectory Planning via Unified BEV Abstraction](https://arxiv.org/abs/2509.25249)
  - Guancheng Chen, Sheng Yang, Tong Zhan, Jian Wang
  - Publish Date: 2025.09.27
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces BEV-VLM, a framework for trajectory planning that uses Vision-Language Models with Bird's-Eye View feature maps as visual inputs.
    - Utilizes a unified BEV-HD Map format from fused multi-modal sensor data for a geometrically consistent scene description.
    - Demonstrates 44.8% improvements in planning accuracy and complete collision avoidance on the nuScenes dataset.

- [MTRDrive: Memory-Tool Synergistic Reasoning for Robust Autonomous Driving in Corner Cases](https://arxiv.org/abs/2509.20843)
  - Ziang Luo, Kangan Qian, Jiahua Wang, Yuechen Luo, Jinyu Miao, Zheng Fu, Yunlong Wang, Sicong Jiang, Zilin Huang, Yifei Hu, Yuhao Yang, Hao Ye, Mengmeng Yang, Xiaojian Dong, Kun Jiang, Diange Yang
  - Publish Date: 2025.09.25
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces MTRDrive, a framework integrating procedural driving experiences with a dynamic toolkit to enhance generalization and proactive decision-making for end-to-end autonomous driving.
    - Proposes a closed-loop system combining a memory-based experience retrieval mechanism with dynamic toolkits to improve reasoning and decision-making.
    - Achieves state-of-the-art performance on the NAVSIM benchmark and demonstrates strong zero-shot generalization on a new Roadwork-VLM benchmark.

- [Universal Camouflage Attack on Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2509.20196)
  - Dehong Kong, Sifan Yu, Siyuan Liang, Jiawei Liang, Jianhou Gan, Aishan Liu, Wenqi Ren
  - Publish Date: 2025.09.24
  - Task: End-to-End
  - Summary：
    - Proposes the first Universal Camouflage Attack (UCA) framework for Vision-Language Models in Autonomous Driving, generating physically realizable camouflage textures that generalize across commands and model architectures.
    - Introduces a feature divergence loss (FDL) targeting encoder and projection layer vulnerabilities, along with a multi-scale learning strategy for robustness to viewpoint and scale changes in real-world scenarios.
    - Demonstrates strong attack performance, inducing incorrect driving commands across various VLM-AD models and significantly surpassing existing methods, with high robustness under diverse dynamic conditions.

- [Discrete Diffusion for Reflective Vision-Language-Action Models in Autonomous Driving](https://arxiv.org/abs/2509.20109)
  - Pengxiang Li, Yinan Zheng, Yue Wang, Huimin Wang, Hang Zhao, Jingjing Liu, Xianyuan Zhan, Kun Zhan, Xianpeng Lang
  - Publish Date: 2025.09.24
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Introduces ReflectDrive, a learning-based framework integrating a reflection mechanism for safe trajectory generation via discrete diffusion, addressing limitations of imitation learning in Vision-Language-Action models.
    - Proposes a safety-aware reflection mechanism that performs iterative self-correction without gradient computation, using local search to identify unsafe tokens and inpainting-based regeneration for safe anchors.
    - Evaluated on the NAVSIM benchmark, demonstrating significant advantages in safety-critical trajectory generation for autonomous driving systems.

- [Orchestrate, Generate, Reflect: A VLM-Based Multi-Agent Collaboration Framework for Automated Driving Policy Learning](https://arxiv.org/abs/2509.17042)
  - Zengqi Peng, Yusen Xie, Yubin Wang, Rui Yang, Qifeng Chen, Jun Ma
  - Publish Date: 2025.09.21
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - Proposes OGR, a novel automated driving policy learning framework that leverages a vision-language model (VLM)-based multi-agent collaboration system to automate the design of reward functions and training curricula.
    - Introduces a hierarchical agent system with an orchestrator, generation, and reflection module, enhanced by a memory module and a parallel generation scheme with human-in-the-loop augmentation for robust policy evolution.
    - Demonstrates superior performance, generalizability across urban scenarios in CARLA, and compatibility with various RL algorithms, with real-world experiments validating its practical viability.

- [Are VLMs Ready for Lane Topology Awareness in Autonomous Driving?](https://arxiv.org/abs/2509.16654)
  - Xin Chen, Jia He, Maozheng Li, Dongliang Xu, Tianyu Wang, Yixiao Chen, Zhixin Lin, Yue Yao
  - Publish Date: 2025.09.20
  - Task: VQA
  - Summary：
    - Systematically evaluates Vision-Language Models (VLMs) on their capability for road topology understanding, a key requirement for safe autonomous driving.
    - Proposes four diagnostic VQA tasks based on bird's-eye-view lane representations to capture essential components of spatial topology reasoning.
    - Finds that spatial reasoning remains a fundamental bottleneck for current VLMs, with performance correlating with model size, reasoning token length, and provided examples.

- [CoReVLA: A Dual-Stage End-to-End Autonomous Driving Framework for Long-Tail Scenarios via Collect-and-Refine](https://arxiv.org/abs/2509.15968)
  - Shiyu Fang, Yiming Cui, Haoyang Liang, Chen Lv, Peng Hang, Jian Sun
  - Publish Date: 2025.09.19
  - Code: [CoReVLA](https://github.com/FanGShiYuu/CoReVLA)
  - Task: End-to-End
  - Datasets: [Bench2Drive](https://thinklab-sjtu.github.io/Bench2Drive/)
  - Summary：
    - CoReVLA, a continual learning end-to-end autonomous driving framework that improves performance in long-tail, safety-critical scenarios via a dual-stage process of data Collection and behavior Refinement.
    - The framework is fine-tuned on driving QA data, collects driver takeover data in CAVE simulation, and is refined via Direct Preference Optimization (DPO) to learn from human preferences and avoid reward hacking.
    - On the Bench2Drive benchmark, CoReVLA achieves a Driving Score of 72.18 and a Success Rate of 50%, outperforming state-of-the-art methods in long-tail scenarios.

- [AdaThinkDrive: Adaptive Thinking via Reinforcement Learning for Autonomous Driving](https://arxiv.org/abs/2509.13769)
  - Yuechen Luo, Fang Li, Shaoqing Xu, Zhiyi Lai, Lei Yang, Qimao Chen, Ziang Luo, Zixun Xie, Shengyin Jiang, Jiaxin Liu, Long Chen, Bing Wang, Zhi-xin Yang
  - Publish Date: 2025.09.17
  - Task: End-to-End
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - AdaThinkDrive, a novel Vision-Language-Action (VLA) framework with a dual-mode reasoning mechanism (fast answering and slow thinking) for adaptive reasoning in autonomous driving.
    - Introduces an Adaptive Think Reward strategy with Group Relative Policy Optimization (GRPO) to reward the model for selectively applying Chain of Thought (CoT) reasoning.
    - Achieves state-of-the-art performance on the Navsim benchmark (PDMS of 90.3) while reducing inference time by 14% compared to an always-reasoning baseline.

- [Large Foundation Models for Trajectory Prediction in Autonomous Driving: A Comprehensive Survey](https://arxiv.org/abs/2509.10570)
  - Wei Dai, Shengen Wu, Wei Wu, Zhenhao Wang, Sisuo Lyu, Haicheng Liao, Limin Yu, Weiping Ding, Runwei Guan, Yutao Yue
  - Publish Date: 2025.09.11
  - Task: Prediction
  - Summary：
    - A systematic survey on Large Foundation Models (LFMs), including LLMs and MLLMs, for trajectory prediction in autonomous driving, highlighting their role in enabling interpretable contextual reasoning.
    - Covers core methodologies like trajectory-language mapping, multimodal fusion, and constraint-based reasoning, along with tasks, metrics, datasets, and key challenges.
    - Discusses future research directions such as low-latency inference, causality-aware modeling, and motion foundation models.

- [DepthVision: Enabling Robust Vision-Language Models with GAN-Based LiDAR-to-RGB Synthesis for Autonomous Driving](https://arxiv.org/abs/2509.07463)
  - Sven Kirchner, Nils Purschke, Ross Greer, Alois C. Knoll
  - Publisher: Technical University of Munich
  - Publish Date: 2025.09.09
  - Task: Perception
  - Summary：
    - DepthVision, a multimodal framework enabling Vision-Language Models (VLMs) to exploit LiDAR data without architectural changes or retraining by synthesizing dense RGB-like images from sparse LiDAR point clouds.
    - Introduces a Luminance-Aware Modality Adaptation (LAMA) module that fuses synthesized and real camera images by dynamically weighting each modality based on ambient lighting to compensate for degradation like darkness or motion blur.
    - The design turns LiDAR into a drop-in visual surrogate when RGB is unreliable, extending the operational envelope of existing VLMs, with evaluations showing substantial improvements in low-light scene understanding over RGB-only baselines.

- [OccVLA: Vision-Language-Action Model with Implicit 3D Occupancy Supervision](https://arxiv.org/abs/2509.05578)
  - Ruixun Liu, Lingyu Kong, Derun Li, Hang Zhao
  - Publish Date: 2025.09.06
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes OccVLA, a framework integrating 3D occupancy representations into multimodal reasoning for autonomous driving, using occupancy as both a predictive output and supervisory signal.
    - Learns fine-grained spatial structures from 2D visual inputs without explicit 3D inputs or extra inference overhead, as occupancy predictions can be skipped.
    - Achieves state-of-the-art results on nuScenes for trajectory planning and superior performance on 3D visual question-answering tasks.

- [LatticeWorld: A Multimodal Large Language Model-Empowered Framework for Interactive Complex World Generation](https://arxiv.org/abs/2509.05263)
  - Yinglin Duan, Zhengxia Zou, Tongwei Gu, Wei Jia, Zhan Zhao, Luyi Xu, Xinzhu Liu, Yenan Lin, Hao Jiang, Kang Chen, Shuang Qiu
  - Publish Date: 2025.09.05
  - Project Page: [Demo Video](https://youtu.be/8VWZXpERR18)
  - Task: Generation
  - Summary：
    - LatticeWorld, a 3D world generation framework that leverages lightweight LLMs (LLaMA-2-7B) and Unreal Engine 5 to create large-scale interactive worlds from multimodal textual and visual instructions.
    - The framework streamlines industrial 3D environment production, achieving over a 90× increase in efficiency while maintaining high creative quality compared to traditional manual methods.

- [SAM-LLM: Interpretable Lane Change Trajectory Prediction via Parametric Finetuning](https://arxiv.org/abs/2509.03462)
  - Zhuo Cao, Yunxiao Shi, Min Xu
  - Publish Date: 2025.09.03
  - Task: Prediction
  - Summary：
    - Introduces SAM-LLM, a hybrid architecture that combines Large Language Models (LLMs) for contextual reasoning with a kinematic Sinusoidal Acceleration Model (SAM) for physical precision in autonomous driving trajectory prediction.
    - For lane changes, the model outputs interpretable physical parameters (e.g., lateral displacement, duration) instead of raw coordinates, enabling continuous, plausible trajectories with an 80% reduction in output size compared to coordinate-based methods.
    - Achieves state-of-the-art intention prediction accuracy of 98.73%, matching traditional LLM predictors while offering superior explainability and computational efficiency.

- [KEPT: Knowledge-Enhanced Prediction of Trajectories from Consecutive Driving Frames with Vision-Language Models](https://arxiv.org/abs/2509.02966)
  - Yujin Wang, Tianyi Wang, Quanfeng Liu, Wenxian Fan, Junfeng Jiao, Christian Claudel, Yunbing Yan, Bingzhao Gao, Jianqiang Wang, Hong Chen
  - Publish Date: 2025.09.03
  - Task: Prediction
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - KEPT, a knowledge-enhanced VLM framework for predicting ego trajectories directly from consecutive front-view driving frames.
    - Integrates a temporal frequency-spatial fusion video encoder with a k-means & HNSW retrieval-augmented generation pipeline, using retrieved knowledge in chain-of-thought prompts with planning constraints.
    - Employs a triple-stage fine-tuning paradigm to align the VLM backbone, achieving state-of-the-art open-loop performance on nuScenes.

- [Do LLM Modules Generalize? A Study on Motion Generation for Autonomous Driving](https://arxiv.org/abs/2509.02754)
  - Mingyi Wang, Jingke Wang, Tengju Ye, Junbo Chen, Kaicheng Yu
  - Publish Date: 2025.09.02
  - Task: Prediction
  - Datasets: [Waymo Sim Agents](https://waymo.com/open/)
  - Summary：
    - A comprehensive evaluation of five key LLM modules for transfer to autonomous driving motion generation: tokenizer design, positional embedding, pre-training paradigms, post-training strategies, and test-time computation.
    - Demonstrates that appropriately adapted LLM modules can significantly improve performance on the Waymo Sim Agents benchmark, achieving competitive results.
    - Identifies which techniques transfer effectively, analyzes reasons for failures, and discusses necessary adaptations for the autonomous driving domain.

- [2nd Place Solution for CVPR2024 E2E Challenge: End-to-End Autonomous Driving Using Vision Language Model](https://arxiv.org/abs/2509.02659)
  - Zilong Guo, Yi Luo, Long Sha, Dongxu Wang, Panqu Wang, Chenyang Xu, Yi Yang
  - Publish Date: 2025.09.02
  - Task: End-to-End
  - Summary：
    - A camera-only end-to-end autonomous driving solution that combines architectural design with Vision Language Models (VLMs), achieving 2nd place in the CVPR2024 E2E Challenge.
    - Demonstrates that integrating knowledgeable VLMs into an end-to-end framework yields impressive performance, highlighting the potential of vision-based approaches for driving tasks.

- [AutoDrive-R²: Incentivizing Reasoning and Self-Reflection Capacity for VLA Model in Autonomous Driving](https://arxiv.org/abs/2509.01944)
  - Zhenlong Yuan, Chengxuan Qian, Jing Tang, Rui Chen, Zijian Song, Lei Sun, Xiangxiang Chu, Yujun Cai, Dapeng Zhang, Shuo Li
  - Publish Date: 2025.09.02
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [Waymo](https://waymo.com/open/)
  - Summary：
    - AutoDrive-R², a novel VLA framework that enhances reasoning and self-reflection for autonomous driving via chain-of-thought (CoT) processing and reinforcement learning.
    - Introduces the nuScenesR²-6K CoT dataset for supervised fine-tuning, building a four-step logical chain with self-reflection to connect perception to planning.
    - Employs the GRPO reinforcement learning algorithm within a physics-grounded reward framework to optimize for reliable and realistic trajectory planning.

- [OmniReason: A Temporal-Guided Vision-Language-Action Framework for Autonomous Driving](https://arxiv.org/abs/2509.00789)
  - Pei Liu, Qingtian Ning, Xinyan Lu, Haipeng Liu, Weiliang Ma, Dangen She, Peng Jia, Xianpeng Lang, Jun Ma
  - Publish Date: 2025.08.31
  - Task: Reasoning
  - Summary：
    - OmniReason, a temporal-guided Vision-Language-Action (VLA) framework for autonomous driving, introduces robust spatiotemporal reasoning by jointly modeling dynamic 3D environments and decision-making.
    - It proposes OmniReason-Data, large-scale VLA datasets with dense spatiotemporal annotations generated via a hallucination-mitigated auto-labeling pipeline for physical plausibility and temporal coherence.
    - It develops the OmniReason-Agent architecture with a sparse temporal memory module and an explanation generator, using spatiotemporal knowledge distillation to capture causal reasoning patterns for interpretable, temporally-aware driving.

- [DriveQA: Passing the Driving Knowledge Test](https://arxiv.org/abs/2508.21824)
  - Maolin Wei, Wanzhou Liu, Eshed Ohn-Bar
  - Publish Date: 2025.08.29
  - Project Page: [DriveQA](https://driveqaiccv.github.io/)
  - Task: VQA
  - Datasets: [nuScenes](https://www.nuscenes.org/), [BDD](https://bdd-data.berkeley.edu/)
  - Summary：
    - DriveQA, an extensive open-source text and vision-based benchmark that exhaustively covers traffic regulations and scenarios for evaluating LLMs and MLLMs.
    - Experiments show fine-tuning on DriveQA improves model accuracy in regulatory sign recognition and intersection decision-making, and pretraining on it enhances downstream driving task performance on real-world datasets.

- [DrivingGaussian++: Towards Realistic Reconstruction and Editable Simulation for Surrounding Dynamic Driving Scenes](https://arxiv.org/abs/2508.20965)
  - Yajiao Xiong, Xiaoyu Zhou, Yongtao Wan, Deqing Sun, Ming-Hsuan Yang
  - Publish Date: 2025.08.28
  - Project Page: [DrivingGaussian++](https://xiong-creator.github.io/DrivingGaussian_plus.github.io)
  - Task: Generation
  - Summary：
    - DrivingGaussian++, an efficient framework for realistic reconstruction and controllable editing of surrounding dynamic autonomous driving scenes, using incremental 3D Gaussians for static background and a composite dynamic Gaussian graph for moving objects.
    - Integrates a LiDAR prior for detailed, consistent scene reconstruction and supports training-free controllable editing (texture, weather, object manipulation) by leveraging multi-view images, depth priors, and large language models (LLMs) for motion trajectory generation.

- [Drive As You Like: Strategy-Level Motion Planning Based on A Multi-Head Diffusion Model](https://arxiv.org/abs/2508.16947)
  - Fan Ding, Xuewen Luo, Hwa Hui Tew, Ruturaj Reddy, Xikun Wang, Junn Yong Loo
  - Publish Date: 2025.08.23
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - Proposes a diffusion-based multi-head trajectory planner (M-diffusion planner) fine-tuned with Group Relative Policy Optimization (GRPO) to learn diverse policy-specific driving behaviors.
    - Incorporates a large language model (LLM) at inference to guide strategy selection for dynamic, instruction-aware planning without model switching.
    - Achieves state-of-the-art performance on the nuPlan benchmark, with generated trajectories showing clear diversity to satisfy multi-modal driving requirements.

- [Seeing Clearly, Forgetting Deeply: Revisiting Fine-Tuned Video Generators for Driving Simulation](https://arxiv.org/abs/2508.16512)
  - Chun-Peng Chang, Chen-Yu Wang, Julian Schmidt, Holger Caesar, Alain Pagani
  - Publish Date: 2025.08.22
  - Task: Generation
  - Datasets: [Waymo](https://waymo.com/open/), [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Investigates the trade-off in fine-tuning video generators for driving simulation, where visual fidelity improves but spatial accuracy for dynamic elements may degrade.
    - Attributes this degradation to a shift in alignment between visual quality and dynamic understanding objectives in the repetitive context of driving scenes.
    - Shows that simple continual learning strategies, like replay from diverse domains, can preserve spatial accuracy while maintaining strong visual quality.

- [Prune2Drive: A Plug-and-Play Framework for Accelerating Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2508.13305)
  - Minhao Xiong, Zichen Wen, Zhuangcheng Gu, Xuyang Liu, Rui Zhang, Hengrui Kang, Jiabing Yang, Junyuan Zhang, Weijia Li, Conghui He, Yafei Wang, Linfeng Zhang
  - Publish Date: 2025.08.18
  - Task: End-to-End
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM), [DriveLMM-o1](https://github.com/ayesha-ishaq/DriveLMM-o1)
  - Summary：
    - Prune2Drive, a plug-and-play visual token pruning framework for multi-view VLMs in autonomous driving, addressing computational overhead from high-resolution, multi-view images.
    - Introduces a diversity-aware token selection mechanism inspired by farthest point sampling and a view-adaptive pruning controller to learn optimal pruning ratios per camera view.
    - Achieves significant speedups and memory savings (e.g., 6.40× speedup, 13.4% of original FLOPs with 10% tokens) while maintaining task performance on DriveLM and DriveLMM-o1 benchmarks.

- [ViLaD: A Large Vision Language Diffusion Framework for End-to-End Autonomous Driving](https://arxiv.org/abs/2508.12603)
  - Can Cui, Yupeng Zhou, Juntong Peng, Sung-Yeon Park, Zichong Yang, Prashanth Sankaranarayanan, Jiaru Zhang, Ruqi Zhang, Ziran Wang
  - Publish Date: 2025.08.18
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Introduces ViLaD, a novel Large Vision Language Diffusion (LVLD) framework for end-to-end autonomous driving that uses a masked diffusion model for parallel generation of driving decisions, reducing latency.
    - The framework supports bidirectional reasoning and progressive easy-first generation, outperforming autoregressive VLM baselines in planning accuracy and speed on nuScenes.
    - Demonstrates practical viability through real-world deployment on an autonomous vehicle for an interactive parking task, achieving a near-zero failure rate.

- [LMAD: Integrated End-to-End Vision-Language Model for Explainable Autonomous Driving](https://arxiv.org/abs/2508.12404)
  - Nan Song, Bozhou Zhang, Xiatian Zhu, Jiankang Deng, Li Zhang
  - Publish Date: 2025.08.17
  - Task: End-to-End
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM), [nuScenes-QA](https://www.nuscenes.org/nuscenes#download)
  - Summary：
    - Proposes LMAD, a novel vision-language framework for autonomous driving that emulates modern end-to-end paradigms with comprehensive scene understanding and a task-specialized VLM structure.
    - Introduces preliminary scene interaction and specialized expert adapters within the driving task structure to better align VLMs with autonomous driving scenarios.
    - The approach is designed to be fully compatible with existing VLMs and seamlessly integrate with planning-oriented driving systems, setting a new standard in explainable autonomous driving.

- [ImagiDrive: A Unified Imagination-and-Planning Framework for Autonomous Driving](https://arxiv.org/abs/2508.11428)
  - Jingyu Li, Bozhou Zhang, Xin Jin, Jiankang Deng, Xiatian Zhu, Li Zhang
  - Publish Date: 2025.08.15
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ImagiDrive, a novel end-to-end autonomous driving framework that integrates a VLM-based driving agent with a DWM-based scene imaginer in a unified imagination-and-planning loop.
    - Introduces an early stopping mechanism and a trajectory selection strategy to address efficiency and predictive accuracy challenges in the integration of action-level decisions with high-fidelity pixel-level predictions.

- [VISTA: Vision-Language Imitation of Situational Thinking and Attention for Human-Like Driver Focus in Dynamic Environments](https://arxiv.org/abs/2508.05852)
  - Kaiser Hamid, Khandakar Ashrafi Akbar, Nade Liang
  - Publish Date: 2025.08.07
  - Task: Perception
  - Datasets: [BDD-A](https://bdd-data.berkeley.edu/)
  - Summary：
    - A vision-language framework that models drivers' gaze shifts through natural language, using few-shot and zero-shot learning on single RGB images.
    - Fine-tunes LLaVA on curated BDD-A captions to align visual perception with attention-centric scene understanding, integrating low-level cues and top-down context.
    - Generates driver visual attention allocation and shifting predictions in natural language, offering a new direction for explainable AI in autonomous driving.

- [IRL-VLA: Training an Vision-Language-Action Policy via Reward World Model](https://arxiv.org/abs/2508.06571)
  - Anqing Jiang, Yu Gao, Yiru Wang, Zhigang Sun, Shuo Wang, Yuwen Heng, Hao Sun, Shichen Tang, Lijuan Zhu, Jinhao Chai, Jijun Wang, Zichong Gu, Hao Jiang, Li Sun
  - Publish Date: 2025.08.07
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - IRL-VLA, a novel close-loop Reinforcement Learning framework for autonomous driving using an Inverse Reinforcement Learning reward world model with a Vision-Language-Action (VLA) policy.
    - The framework employs a three-stage paradigm: VLA architecture pretraining via imitation learning, building a lightweight reward world model via IRL, and enhancing planning via specialized PPO reinforcement learning.
    - Achieves state-of-the-art performance on the NAVSIM v2 end-to-end driving benchmark and is the 1st runner up in the CVPR2025 Autonomous Grand Challenge.

- [LiDARCrafter: Dynamic 4D World Modeling from LiDAR Sequences](https://arxiv.org/abs/2508.03692)
  - Ao Liang, Youquan Liu, Yu Yang, Dongyue Lu, Linfeng Li, Lingdong Kong, Huaici Zhao, Wei Tsang Ooi
  - Publish Date: 2025.08.05
  - Task: Generation
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - LiDARCrafter, a unified framework for 4D LiDAR generation and editing from free-form natural language, parsing instructions into ego-centric scene graphs to condition a tri-branch diffusion network.
    - The framework includes an autoregressive module for generating temporally coherent 4D LiDAR sequences and establishes a comprehensive benchmark for standardized evaluation across scene-, object-, and sequence-level metrics.

- [Mapillary Vistas Validation for Fine-Grained Traffic Signs: A Benchmark Revealing Vision-Language Model Limitations](https://arxiv.org/abs/2508.02047)
  - Sparsh Garg, Abhishek Aich
  - Publisher: NEC Laboratories America
  - Publish Date: 2025.08.04
  - Code: [relabeling](https://github.com/nec-labs-ma/relabeling)
  - Task: Perception
  - Datasets: [Mapillary Vistas](https://www.mapillary.com/dataset/vistas)
  - Summary：
    - Presents a new validation set for fine-grained traffic signs, Mapillary Vistas Validation for Traffic Signs (MVV), with pixel-level instance masks and expert annotations.
    - Benchmarks VLMs against DINOv2, showing DINOv2's superior performance on fine-grained recognition and other categories like vehicles and humans.
    - Reveals significant limitations in current VLMs for fine-grained visual understanding and establishes DINOv2 as a strong baseline for autonomous driving perception.

- [Bench2ADVLM: A Closed-Loop Benchmark for Vision-language Models in Autonomous Driving](https://arxiv.org/abs/2508.02028)
  - Tianyuan Zhang, Ting Jin, Lu Wang, Jiangfan Liu, Siyuan Liang, Mingchuan Zhang, Aishan Liu, Xianglong Liu
  - Publish Date: 2025.08.04
  - Task: Evaluation
  - Summary：
    - Bench2ADVLM, a unified hierarchical closed-loop evaluation framework for real-time, interactive assessment of Vision-Language Models (VLMs) in autonomous driving across simulation and physical platforms.
    - Introduces a dual-system adaptation architecture for simulation and a physical control abstraction layer to bridge simulation and reality, enabling closed-loop testing on physical vehicles.
    - Features a self-reflective scenario generation module to automatically explore model behavior and uncover potential failure modes for safety-critical scenario generation.

- [Beyond Simulation: Benchmarking World Models for Planning and Causality in Autonomous Driving](https://arxiv.org/abs/2508.01922)
  - Hunter Schofield, Mohammed Elmahgiubi, Kasra Rezaee, Jinjun Shan
  - Publisher: York University
  - Publish Date: 2025.08.03
  - Task: Evaluation
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/)
  - Summary：
    - Proposes new metrics to evaluate the robustness of world models as traffic simulators, specifically for their use as pseudo-environments for policy training.
    - Extends the Waymo Open Sim-Agents Challenge (WOSAC) evaluation to include agents causal to the ego vehicle, revealing scenarios where top models fail under trajectory replay.
    - Analyzes state-of-the-art world models under these new metrics to assess their sensitivity to uncontrollable objects and suitability for policy training.

- [Edge-Based Multimodal Sensor Data Fusion with Vision Language Models (VLMs) for Real-time Autonomous Vehicle Accident Avoidance](https://arxiv.org/abs/2508.01057)
  - Fengze Yang, Bo Yu, Yang Zhou, Xuewen Luo, Zhengzhong Tu, Chenxi Liu
  - Publish Date: 2025.08.01
  - Task: Planning
  - Datasets: [DeepAccident](https://github.com/sisl/DeepAccident)
  - Summary：
    - Proposes REACT, a real-time V2X-integrated trajectory optimization framework for autonomous driving based on a fine-tuned lightweight Vision-Language Model (VLM).
    - Integrates infrastructure hazard alerts with onboard sensor data, using visual embeddings and contextual reasoning to generate safety-oriented trajectories.
    - Employs Residual Trajectory Fusion (RTF) and edge-adaptation strategies for efficient deployment, achieving state-of-the-art performance on the DeepAccident benchmark.

- [A Unified Perception-Language-Action Framework for Adaptive Autonomous Driving](https://arxiv.org/abs/2507.23540)
  - Yi Zhang, Erik Leo Haß, Kuo-Yi Chao, Nenad Petrovic, Yinglei Song, Chengdong Wu, Alois Knoll
  - Publisher: Technical University of Munich
  - Publish Date: 2025.07.31
  - Task: Planning
  - Summary：
    - Proposes a unified Perception-Language-Action (PLA) framework integrating multi-sensor fusion with an LLM-augmented Vision-Language-Action architecture for autonomous driving.
    - Features a GPT-4.1-powered reasoning core to couple perception with natural language understanding for context-aware, explainable, and safety-bounded decision-making.
    - Demonstrates superior performance in trajectory tracking, speed prediction, and adaptive planning in complex urban scenarios like intersections with construction zones.

- [FastDriveVLA: Efficient End-to-End Driving via Plug-and-Play Reconstruction-based Token Pruning](https://arxiv.org/abs/2507.23318)
  - Jiajun Cao, Qizhe Zhang, Peidong Jia, Xuhui Zhao, Bo Lan, Xiaoan Zhang, Zhuo Li, Xiaobao Wei, Sixiang Chen, Liyun Li, Xianming Liu, Ming Lu, Yang Wang, Shanghang Zhang
  - Publish Date: 2025.07.31
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - FastDriveVLA, a novel reconstruction-based vision token pruning framework for autonomous driving, featuring a plug-and-play visual token pruner called ReconPruner that prioritizes foreground information via MAE-style pixel reconstruction.
    - Introduces an adversarial foreground-background reconstruction strategy to train ReconPruner and a new large-scale dataset, nuScenes-FG, with 241K image-mask pairs of annotated foreground regions.
    - Achieves state-of-the-art results on the nuScenes open-loop planning benchmark across different pruning ratios, enabling efficient end-to-end driving by reducing the computational cost of long visual tokens in VLA models.

- [FASTopoWM: Fast-Slow Lane Segment Topology Reasoning with Latent World Models](https://arxiv.org/abs/2507.23325)
  - Yiming Yang, Hongbin Lin, Yueru Luo, Suzhong Fu, Chao Zheng, Xinrui Yan, Shuqi Mei, Kun Tang, Shuguang Cui, Zhen Li
  - Publish Date: 2025.07.31
  - Task: Perception, Reasoning
  - Datasets: [OpenLane-V2](https://github.com/OpenDriveLab/OpenLane-V2)
  - Summary：
    - FASTopoWM, a novel fast-slow lane segment topology reasoning framework augmented with latent world models for comprehensive BEV road scene understanding.
    - The framework enables parallel supervision of historical and new queries to reduce pose estimation failure impact and introduces latent query and BEV world models for improved temporal perception.
    - Demonstrates state-of-the-art performance on the OpenLane-V2 benchmark for lane segment detection and centerline perception.

- [Vision-Language Cross-Attention for Real-Time Autonomous Driving](https://arxiv.org/abs/2507.23064)
  - Santosh Patapati, Trisanth Srinivasan, Murari Ambati
  - Publish Date: 2025.07.30
  - Task: End-to-End
  - Datasets: [MD-NEX Outdoor-Driving](https://github.com/autonomousvision/navsim)
  - Summary：
    - XYZ-Drive, a single vision-language model for autonomous driving that reads a front-camera frame, an overhead map, and a waypoint to output steering and speed.
    - It uses a lightweight goal-centered cross-attention layer to fuse waypoint, image, and map tokens before processing with a fine-tuned LLaMA-3.2 11B model.
    - The model achieves 95% success on the MD-NEX benchmark, surpassing prior methods, and ablations confirm the importance of each modality and the fusion mechanism.

- [SafeDriveRAG: Towards Safe Autonomous Driving with Knowledge Graph-based Retrieval-Augmented Generation](https://arxiv.org/abs/2507.21585)
  - Hao Ye, Mengshi Qi, Zhaohong Liu, Liang Liu, Huadong Ma
  - Publish Date: 2025.07.29
  - Code: [SafeDriveRAG](https://github.com/Lumos0507/SafeDriveRAG)
  - Task: VQA
  - Datasets: [SafeDrive228K](https://github.com/Lumos0507/SafeDriveRAG)
  - Summary：
    - Introduces SafeDrive228K, a large-scale multimodal VQA benchmark with 228K examples across 18 sub-tasks for evaluating traffic safety comprehension in driving scenarios.
    - Proposes a plug-and-play multimodal knowledge graph-based retrieval-augmented generation (RAG) framework with a multi-scale subgraph retrieval algorithm.
    - Demonstrates that the RAG framework significantly improves performance on safety-critical tasks across five mainstream VLMs.

- [DriveAgent-R1: Advancing VLM-based Autonomous Driving with Active Perception and Hybrid Thinking](https://arxiv.org/abs/2507.20879)
  - Weicheng Zheng, Xiaofei Mao, Nanfei Ye, Pengxiang Li, Kun Zhan, Xianpeng Lang, Hang Zhao
  - Publish Date: 2025.07.28
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - DriveAgent-R1, the first autonomous driving agent with active perception for planning, proactively invokes tools for visual reasoning to ground decisions in visual evidence.
    - Introduces a hybrid thinking framework that adaptively switches between text-only reasoning and tool-augmented visual reasoning based on scene complexity.
    - Trained via a three-stage progressive strategy with a core Cascaded Reinforcement Learning phase, achieving competitive performance with 3B parameters on Drive-Internal and nuScenes datasets.

- [VESPA: Towards un(Human)supervised Open-World Pointcloud Labeling for Autonomous Driving](https://arxiv.org/abs/2507.20397)
  - Levente Tempfli, Esteban Rivera, Markus Lienkamp
  - Publisher: Technical University of Munich
  - Publish Date: 2025.07.27
  - Task: Perception
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - VESPA, a multimodal autolabeling pipeline that fuses LiDAR geometry with camera semantics for scalable 3D pseudolabel generation without ground-truth or HD maps.
    - Leverages vision-language models (VLMs) for open-vocabulary object labeling and detection refinement directly in the point cloud domain, supporting novel category discovery.

- [VLMPlanner: Integrating Visual Language Models with Motion Planning](https://arxiv.org/abs/2507.20342)
  - Zhipeng Tang, Sha Zhang, Jiajun Deng, Chenjie Wang, Guoliang You, Yuting Huang, Xinrui Lin, Yanyong Zhang
  - Publish Date: 2025.07.27
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan)
  - Summary：
    - VLMPlanner, a hybrid framework combining a learning-based real-time planner with a vision-language model (VLM) that reasons over raw multi-view images for robust trajectory generation.
    - Introduces a Context-Adaptive Inference Gate (CAI-Gate) to dynamically adjust VLM inference frequency based on scene complexity, balancing performance and computational efficiency.
    - Evaluated on the nuPlan benchmark, demonstrating superior planning in scenarios with intricate road conditions and dynamic elements.

- [BEV-LLM: Leveraging Multimodal BEV Maps for Scene Captioning in Autonomous Driving](https://arxiv.org/abs/2507.19370)
  - Felix Brandstaetter, Erik Schuetz, Katharina Winter, Fabian Flohr
  - Publish Date: 2025.07.25
  - Task: Perception
  - Datasets: [nuCaption](https://www.nuscenes.org/nuimages), [nuView](https://www.nuscenes.org/nuimages), [GroundView](https://www.nuscenes.org/nuimages)
  - Summary：
    - BEV-LLM, a lightweight model for 3D scene captioning in autonomous driving, leveraging BEVFusion to combine LiDAR and multi-view images with a novel absolute positional encoding.
    - Achieves competitive performance on nuCaption, surpassing state-of-the-art by up to 5% in BLEU scores, using a small 1B parameter base model.
    - Introduces and benchmarks two new datasets, nuView and GroundView, to better assess scene captioning across diverse driving scenarios and object grounding.

- [BetterCheck: Towards Safeguarding VLMs for Automotive Perception Systems](https://arxiv.org/abs/2507.17722)
  - Malsha Ashani Mahawatta Dona, Beatriz Cabrero-Daniel, Yinan Yu, Christian Berger
  - Publisher: University of Gothenburg
  - Publish Date: 2025.07.23
  - Task: Perception
  - Datasets: [Waymo Open Dataset](https://waymo.com/open/)
  - Summary：
    - Proposes BetterCheck, a method for detecting hallucinations in Vision-Language Models (VLMs) to safeguard their use in automotive perception systems.
    - Systematically assesses the performance of 3 state-of-the-art VLMs on diverse traffic situations from the Waymo Open Dataset, finding they exhibit strong understanding but remain prone to hallucination.

- [VLM-UDMC: VLM-Enhanced Unified Decision-Making and Motion Control for Urban Autonomous Driving](https://arxiv.org/abs/2507.15266)
  - Haichao Liu, Haoren Guo, Pei Liu, Benshan Ma, Yuxiang Zhang, Jun Ma, Tong Heng Lee
  - Publish Date: 2025.07.21
  - Code: [VLM-UDMC](https://github.com/henryhcliu/vlmudmc.git)
  - Task: Planning
  - Summary：
    - Proposes VLM-UDMC, a vision-language model-enhanced framework for unified decision-making and motion control in urban autonomous driving, incorporating scene reasoning and risk-aware insights.
    - Features a two-step reasoning policy with Retrieval-Augmented Generation (RAG) in an upper-level slow system to dynamically reconfigure motion planning based on real-time environmental changes.
    - Employs a lightweight multi-kernel decomposed LSTM for real-time trajectory prediction of traffic participants and validates the framework through simulations and real-world experiments.

- [AGENTS-LLM: Augmentative GENeration of Challenging Traffic Scenarios with an Agentic LLM Framework](https://arxiv.org/abs/2507.13729)
  - Yu Yao, Salil Bhatnagar, Markus Mazzola, Vasileios Belagiannis, Igor Gilitschenski, Luigi Palmieri, Simon Razniewski, Marcel Hallgarten
  - Publish Date: 2025.07.18
  - Task: Planning
  - Summary：
    - Introduces a novel LLM-agent based framework for augmenting real-world traffic scenarios using natural language descriptions to generate challenging test cases for autonomous driving planners.
    - Employs an agentic design to enable fine-grained control over scenario generation and maintain high performance with smaller, cost-effective LLMs, sidestepping the need for massive datasets or manual expert augmentation.

- [Orbis: Overcoming Challenges of Long-Horizon Prediction in Driving World Models](https://arxiv.org/abs/2507.13162)
  - Arian Mousakhan, Sudhanshu Mittal, Silvio Galesso, Karim Farid, Thomas Brox
  - Publisher: University of Freiburg
  - Publish Date: 2025.07.17
  - Project Page: [Orbis](https://lmb-freiburg.github.io/orbis.github.io/)
  - Code: [Orbis](https://lmb-freiburg.github.io/orbis.github.io/)
  - Task: Prediction
  - Summary：
    - A driving world model designed to overcome challenges in long-horizon generation and generalization to difficult scenarios, using simple design choices without additional supervision or sensors.
    - Achieves state-of-the-art performance with only 469M parameters trained on 280h of video data, excelling in challenging scenarios like turning maneuvers and urban traffic.
    - Introduces a hybrid tokenizer for a side-by-side comparison, concluding that a continuous autoregressive model is less brittle and more powerful than a model built on discrete tokens.

- [World Model-Based End-to-End Scene Generation for Accident Anticipation in Autonomous Driving](https://arxiv.org/abs/2507.12762)
  - Yanchen Guan, Haicheng Liao, Chengyue Wang, Xingcheng Liu, Jiaxun Zhang, Zhenning Li
  - Publish Date: 2025.07.17
  - Task: Generation
  - Datasets: [New Benchmark Dataset](https://arxiv.org/abs/2507.12762)
  - Summary：
    - Proposes a framework combining generative scene augmentation with adaptive temporal reasoning for reliable accident anticipation, addressing data scarcity and missing object-level cues.
    - Develops a video generation pipeline using a world model guided by domain-informed prompts to create high-resolution, statistically consistent driving scenarios, enriching edge cases.
    - Constructs a dynamic prediction model with strengthened graph convolutions and dilated temporal operators to handle data incompleteness and visual noise, and releases a new benchmark dataset.

- [ReAL-AD: Towards Human-Like Reasoning in End-to-End Autonomous Driving](https://arxiv.org/abs/2507.12499)
  - Yuhang Lu, Jiadong Tu, Yuexin Ma, Xinge Zhu
  - Publisher: 4DV Lab
  - Publish Date: 2025.07.16
  - Project Page: [ReAL-AD](https://4dvlab.github.io/project_page/realad)
  - Task: End-to-End
  - Summary：
    - Proposes ReAL-AD, a Reasoning-Augmented Learning framework that structures decision-making based on a three-tier human cognitive model: Driving Strategy, Driving Decision, and Driving Operation.
    - Integrates Vision-Language Models (VLMs) to enhance situational awareness and introduces a Strategic Reasoning Injector, Tactical Reasoning Integrator, and Hierarchical Trajectory Decoder for hierarchical reasoning and trajectory execution.
    - Extensive evaluations show the framework improves planning accuracy and safety by over 30%, making end-to-end autonomous driving more interpretable and aligned with human-like reasoning.

- [Unreal is all you need: Multimodal ISAC Data Simulation with Only One Engine](https://arxiv.org/abs/2507.08716)
  - Kongwu Huang, Shiyi Mu, Jun Jiang, Yuan Gao, Shugong Xu
  - Publisher: Shanghai University
  - Publish Date: 2025.07.11
  - Code: [Great-MCD](https://github.com/hkw-xg/Great-MCD)
  - Task: Generation
  - Datasets: [Great-MSD](https://github.com/hkw-xg/Great-MCD)
  - Summary：
    - Proposes Great-X, a single-engine multimodal data twin platform that reconstructs Sionna's ray-tracing within Unreal Engine and integrates with autonomous driving tools for efficient, synchronized simulation of CSI, RGB, Radar, and LiDAR data.
    - Constructs an open-source, large-scale, low-altitude UAV multimodal synaesthesia dataset named Great-MSD and proposes a baseline CSI-based UAV 3D localization algorithm, demonstrating its feasibility across different CSI simulation engines.

- [VisioPath: Vision-Language Enhanced Model Predictive Control for Safe Autonomous Navigation in Mixed Traffic](https://arxiv.org/abs/2507.06441)
  - Shanting Wang, Panagiotis Typaldos, Chenjun Li, Andreas A. Malikopoulos
  - Publish Date: 2025.07.08
  - Task: Planning
  - Datasets: [SUMO](https://www.eclipse.org/sumo/)
  - Summary：
    - A novel framework combining vision-language models (VLMs) with model predictive control (MPC) for safe autonomous driving in dynamic traffic.
    - Leverages a bird's-eye view pipeline and zero-shot VLM to extract structured vehicle information, constructing elliptical collision-avoidance potential fields for trajectory planning.
    - Implements a finite-horizon optimal control problem solved via differential dynamic programming with adaptive regularization and an event-triggered MPC loop, including a safety verification layer.

- [LeAD: The LLM Enhanced Planning System Converged with End-to-end Autonomous Driving](https://arxiv.org/abs/2507.05754)
  - Yuhang Zhang, Jiaqi Liu, Chengkai Xu, Peng Hang, Jian Sun
  - Publish Date: 2025.07.08
  - Task: Planning
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - LeAD, a dual-rate autonomous driving architecture integrating imitation learning-based end-to-end frameworks with large language model (LLM) augmentation for enhanced scenario comprehension and decision-making.
    - The system uses a high-frequency E2E subsystem for real-time cycles and a low-frequency LLM module that employs multi-modal perception fusion and chain-of-thought reasoning to handle complex scenarios and edge cases.

- [NRSeg: Noise-Resilient Learning for BEV Semantic Segmentation via Driving World Models](https://arxiv.org/abs/2507.04002)
  - Siyu Li, Fei Teng, Yihong Cao, Kailun Yang, Zhiyong Li, Yaonan Wang
  - Publish Date: 2025.07.05
  - Code: [NRSeg](https://github.com/lynn-yu/NRSeg)
  - Task: Perception
  - Summary：
    - Proposes NRSeg, a noise-resilient learning framework for BEV semantic segmentation to harness synthetic data from driving world models.
    - Introduces a Perspective-Geometry Consistency Metric (PGCM) to evaluate the guidance capability of generated data and a Bi-Distribution Parallel Prediction (BiDPP) module to enhance model robustness.
    - Achieves state-of-the-art performance with mIoU improvements of 13.8% and 11.4% in unsupervised and semi-supervised BEV segmentation tasks, respectively.

- [FMOcc: TPV-Driven Flow Matching for 3D Occupancy Prediction with Selective State Space Model](https://arxiv.org/abs/2507.02250)
  - Jiangxia Chen, Tongyuan Huang, Ke Song
  - Publish Date: 2025.07.03
  - Task: Prediction
  - Datasets: [Occ3D-nuScenes](https://github.com/OpenDriveLab/Occ3D), [OpenOcc](https://github.com/OpenDriveLab/OpenOcc)
  - Summary：
    - Proposes FMOcc, a Tri-perspective View (TPV) refinement occupancy network with a flow matching selective state space model for few-frame 3D occupancy prediction.
    - Introduces a Flow Matching SSM module (FMSSM) to generate missing features and a TPV SSM layer with Plane Selective SSM (PS3M) to selectively filter TPV features, enhancing efficiency and prediction for distant scenes.
    - Designs a Mask Training (MT) method to improve robustness against sensor data loss, achieving state-of-the-art results on Occ3D-nuScenes and OpenOcc datasets.

- [VLAD: A VLM-Augmented Autonomous Driving Framework with Hierarchical Planning and Interpretable Decision Process](https://arxiv.org/abs/2507.01284)
  - Cristian Gariboldi, Hayato Tokida, Ken Kinjo, Yuki Asada, Alexander Carballo
  - Publish Date: 2025.07.02
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - VLAD, a vision-language autonomous driving model integrating a fine-tuned VLM with the VAD end-to-end system, using custom QA datasets to enhance spatial reasoning.
    - The system generates high-level navigational commands and interpretable natural language explanations for driving decisions, improving transparency.
    - Evaluation on nuScenes shows a 31.82% reduction in average collision rates compared to baseline methods.

- [LLM-based Realistic Safety-Critical Driving Video Generation](https://arxiv.org/abs/2507.01264)
  - Yongjie Fu, Ruijian Zha, Pei Tian, Xuan Di
  - Publish Date: 2025.07.02
  - Task: Generation
  - Datasets: [CARLA](https://carla.org/)
  - Summary：
    - A novel framework leveraging Large Language Models (LLMs) for few-shot code generation to automatically synthesize diverse and safety-critical driving scenarios within the CARLA simulator.
    - Integrates a video generation pipeline using Cosmos-Transfer1 with ControlNet to convert rendered simulation scenes into realistic driving videos, bridging the simulation-to-real appearance gap.
    - Enables controllable generation of rare edge cases, such as occluded pedestrian crossings or sudden vehicle cut-ins, for simulation-based testing of autonomous vehicles.

- [World4Drive: End-to-End Autonomous Driving via Intention-aware Physical Latent World Model](https://arxiv.org/abs/2507.00603)
  - Yupeng Zheng, Pengxuan Yang, Zebin Xing, Qichao Zhang, Yuhang Zheng, Yinfeng Gao, Pengfei Li, Teng Zhang, Zhongpu Xia, Peng Jia, Dongbin Zhao
  - Publisher: University of Chinese Academy of Sciences
  - Publish Date: 2025.07.01
  - Code: [World4Drive](https://github.com/ucaszyp/World4Drive)
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/), [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - World4Drive, an end-to-end autonomous driving framework that uses vision foundation models to build latent world models for generating and evaluating multi-modal planning trajectories without perception annotations.
    - The framework extracts scene features and intentions, generates trajectories, predicts future states in latent space, and uses a selector module to choose the best trajectory via self-supervised alignment.
    - Achieves state-of-the-art performance on nuScenes and NavSim benchmarks with significant reductions in L2 error and collision rate, and faster training convergence.

- [When Digital Twins Meet Large Language Models: Realistic, Interactive, and Editable Simulation for Autonomous Driving](https://arxiv.org/abs/2507.00319)
  - Tanmay Vilas Samak, Chinmay Vilas Samak, Bing Li, Venkat Krovi
  - Publish Date: 2025.06.30
  - Task: Generation
  - Summary：
    - A unified framework for creating high-fidelity digital twins to accelerate autonomous driving research, balancing dynamical fidelity, photorealistic rendering, context-relevant scenario orchestration, and real-time performance.
    - Leverages physics-based and data-driven techniques for real2sim reconstruction with geometric/photorealistic accuracy and infuses assets with physical properties for real-time dynamical simulation.
    - Incorporates a large language model (LLM) interface to flexibly edit driving scenarios online via natural language prompts, demonstrating high structural similarity, frame rates, and prompt handling capabilities.

- [StyleDrive: Towards Driving-Style Aware Benchmarking of End-To-End Autonomous Driving](https://arxiv.org/abs/2506.23982)
  - Ruiyang Hao, Bowen Jing, Haibao Yu, Zaiqing Nie
  - Publish Date: 2025.06.30
  - Project Page: [StyleDrive](https://styledrive.github.io/)
  - Task: Evaluation
  - Datasets: [StyleDrive](https://huggingface.co/datasets/Ryhn98/StyleDrive-Dataseta)
  - Summary：
    - Introduces the first large-scale real-world dataset explicitly curated for personalized end-to-end autonomous driving (E2EAD), integrating scene topology with dynamic context and semantics via a fine-tuned vision-language model.
    - Proposes a hybrid annotation pipeline combining behavioral analysis, heuristics, and VLM reasoning, refined through human-in-the-loop verification.
    - Establishes the first standardized benchmark for evaluating personalized E2EAD models, showing that incorporating driving preferences improves behavioral alignment with human demonstrations.

- [Epona: Autoregressive Diffusion World Model for Autonomous Driving](https://arxiv.org/abs/2506.24113)
  - Kaiwen Zhang, Zhenyu Tang, Xiaotao Hu, Xingang Pan, Xiaoyang Guo, Yuan Liu, Jingwei Huang, Li Yuan, Qian Zhang, Xiao-Xiao Long, Xun Cao, Wei Yin
  - Publisher: Tsinghua University
  - Publish Date: 2025.06.30
  - Project Page: [Epona](https://github.com/Kevin-thu/Epona/)
  - Code: [Epona](https://github.com/Kevin-thu/Epona/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - Epona, an autoregressive diffusion world model for autonomous driving that enables localized spatiotemporal distribution modeling via decoupled spatiotemporal factorization and modular trajectory/video prediction.
    - Introduces a novel chain-of-forward training strategy to address error accumulation in autoregressive loops, achieving state-of-the-art performance with 7.4% FVD improvement and minutes-longer prediction duration.
    - The learned world model serves as a real-time motion planner, outperforming strong end-to-end planners on NAVSIM benchmarks.

- [DriveMRP: Enhancing Vision-Language Models with Synthetic Motion Data for Motion Risk Prediction](https://arxiv.org/abs/2507.02948)
  - Zhiyi Hou, Enhui Ma, Fang Li, Zhiyi Lai, Kalok Ho, Zhanqian Wu, Lijun Zhou, Long Chen, Chitian Sun, Haiyang Sun, Bing Wang, Guang Chen, Hangjun Ye, Kaicheng Yu
  - Publish Date: 2025.06.28
  - Code: [DriveMRP](https://github.com/SII-HZY/DriveMRP)
  - Task: Prediction
  - Summary：
    - Introduces DriveMRP, a method to enhance Vision-Language Model (VLM) motion risk prediction by synthesizing high-risk motion data via a Bird's-Eye View (BEV) based simulation.
    - Proposes the DriveMRP-Agent framework with a novel information injection strategy for global context, ego perspective, and trajectory projection to improve spatial reasoning.
    - Demonstrates significant performance gains, boosting accident recognition accuracy from 27.13% to 88.03% on synthetic data and from 29.42% to 68.50% in zero-shot real-world evaluation.

- [Case-based Reasoning Augmented Large Language Model Framework for Decision Making in Realistic Safety-Critical Driving Scenarios](https://arxiv.org/abs/2506.20531)
  - Wenbin Gan, Minh-Son Dao, Koji Zettsu
  - Publisher: NICT, University of Hyogo
  - Publish Date: 2025.06.25
  - Task: Planning
  - Summary：
    - Presents a Case-Based Reasoning Augmented LLM (CBR-LLM) framework for evasive maneuver decision-making in complex, safety-critical driving scenarios.
    - Integrates semantic scene understanding from dashcam videos with retrieval of relevant past driving cases to generate context-sensitive, human-aligned maneuver recommendations.
    - Demonstrates improved decision accuracy, justification quality, and alignment with human experts across multiple LLMs, with risk-aware prompting and similarity-based case retrieval enhancing performance.

- [Unified Vision-Language-Action Model](https://arxiv.org/abs/2506.19850)
  - Yuqi Wang, Xinghang Li, Wenxuan Wang, Junbo Zhang, Yingyan Li, Yuntao Chen, Xinlong Wang, Zhaoxiang Zhang
  - Publish Date: 2025.06.24
  - Task: Planning
  - Datasets: [CALVIN](https://github.com/mees/calvin), [LIBERO](https://libero-project.github.io/), [Simplenv-Bridge](https://simpler-env.github.io/), [ALOHA](https://mobile-aloha.github.io/)
  - Summary：
    - UniVLA, a unified and native multimodal VLA model that autoregressively models vision, language, and action signals as discrete token sequences for flexible multimodal task learning.
    - Incorporates world modeling during post-training to capture causal dynamics from videos, facilitating effective transfer to downstream policy learning, especially for long-horizon tasks.
    - Achieves new state-of-the-art results on simulation benchmarks (e.g., 95.5% on LIBERO) and demonstrates broad applicability on real-world ALOHA manipulation and autonomous driving.

- [Drive-R1: Bridging Reasoning and Planning in VLMs for Autonomous Driving with Reinforcement Learning](https://arxiv.org/abs/2506.18234)
  - Yue Li, Meng Tian, Dechang Zhu, Jiangtong Zhu, Zhenyu Lin, Zhiwei Xiong, Xinhai Zhao
  - Publish Date: 2025.06.23
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/), [DriveLM-nuScenes](https://github.com/OpenDriveLab/DriveLM)
  - Summary：
    - Proposes Drive-R1, a domain-specific VLM designed to bridge scenario reasoning and motion planning for autonomous driving.
    - Employs a two-stage training approach: supervised fine-tuning on a dataset with chain-of-thought reasoning, followed by reinforcement learning to align reasoning paths with planning outcomes.

- [DRAMA-X: A Fine-grained Intent Prediction and Risk Reasoning Benchmark For Driving](https://arxiv.org/abs/2506.17590)
  - Mihir Godbole, Xiangbo Gao, Zhengzhong Tu
  - Publisher: University of California, Berkeley, University of Michigan
  - Publish Date: 2025.06.21
  - Task: Evaluation
  - Datasets: [DRAMA](https://usa.honda-ri.com/drama)
  - Summary：
    - Introduces DRAMA-X, a fine-grained benchmark for evaluating multi-class intent prediction and risk reasoning in safety-critical driving scenarios, constructed from the DRAMA dataset via an automated annotation pipeline.
    - Proposes SGG-Intent, a lightweight, training-free reasoning framework that uses a VLM-backed scene graph generator and an LLM for compositional reasoning to perform object detection, intent prediction, risk assessment, and action suggestion.
    - Provides structured evaluation of four interrelated autonomous driving tasks and demonstrates that scene-graph-based reasoning enhances intent and risk prediction, especially with explicit contextual modeling.

- [NetRoller: Interfacing General and Specialized Models for End-to-End Autonomous Driving](https://arxiv.org/abs/2506.14589)
  - Ren Xin, Hongji Liu, Xiaodong Mei, Wenru Liu, Maosheng Ye, Zhili Chen, Jun Ma
  - Publish Date: 2025.06.17
  - Code: [NetRoller](https://github.com/Rex-sys-hk/NetRoller)
  - Task: End-to-End
  - Datasets: [nuScenes](https://www.nuscenes.org/)
  - Summary：
    - Proposes NetRoller, an adapter with novel mechanisms to seamlessly integrate General Models (GMs) like LLMs with Specialized Models (SMs) for autonomous driving, addressing asynchronous system challenges.
    - Introduces a three-stage interfacing approach: harvesting efficient LLM representations via early stopping, robust cross-modality translation, and performance enhancement of SMs via Query Shift and Feature Shift mechanisms.
    - Demonstrates significant improvements in human similarity and safety for planning, and precision in detection/mapping tasks on nuScenes, enabling SMs to operate at native frequencies with GM situational awareness.

- [ADRD: LLM-Driven Autonomous Driving Based on Rule-based Decision Systems](https://arxiv.org/abs/2506.14299)
  - Fanzhi Zeng, Siqi Wang, Chuzhao Zhu, Li Li
  - Publish Date: 2025.06.17
  - Task: Planning
  - Summary：
    - ADRD, a novel framework that leverages LLMs to generate executable, rule-based decision systems for interpretable autonomous driving.
    - The framework integrates three core modules: an Information Module, an Agents Module, and a Testing Module to iteratively generate and refine driving tactics.
    - Demonstrates superior performance in interpretability, response speed, and driving performance compared to traditional RL and advanced LLM-based methods.

- [A Hierarchical Test Platform for Vision Language Model (VLM)-Integrated Real-World Autonomous Driving](https://arxiv.org/abs/2506.14100)
  - Yupeng Zhou, Can Cui, Juntong Peng, Zichong Yang, Juanwu Lu, Jitesh H Panchal, Bin Yao, Ziran Wang
  - Publisher: Purdue University
  - Publish Date: 2025.06.17
  - Task: Evaluation
  - Summary:
    - The paper introduces a lightweight, structured, and low-latency middleware pipeline on the vehicle and develops a form of customizable real-world traffic scenarios on a closed test track.

- [AutoVLA: A Vision-Language-Action Model for End-to-End Autonomous Driving with Adaptive Reasoning and Reinforcement Fine-Tuning](https://arxiv.org/abs/2506.13757)
  - Zewei Zhou, Tianhui Cai, Seth Z. Zhao, Yun Zhang, Zhiyu Huang, Bolei Zhou, Jiaqi Ma
  - Publisher: University of California, Los Angeles
  - Publish Date: 2025.06.16
  - Project Page: [AutoVLA](https://autovla.github.io/)
  - Code: [AutoVLA](https://github.com/ucla-mobility/AutoVLA)
  - Task: Planning
  - Datasets: [nuPlan](https://www.nuscenes.org/nuplan), [nuScenes](https://www.nuscenes.org/nuscenes), [Waymo](https://waymo.com/open), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)(Using [CARLA-Garage Dataset](https://github.com/autonomousvision/carla_garage) for Training)
  - Summary:
    - AutoVLA is an end-to-end autonomous driving framework leveraging a pretrained VLM backbone integrated with physical discrete action tokens.
    - Use GRPO to enable adaptive reasoning and further enhance the model’s performance on end-to-end driving tasks.

- [On the Natural Robustness of Vision-Language Models Against Visual Perception Attacks in Autonomous Driving](https://arxiv.org/abs/2506.11472)
  - Pedram MohajerAnsari, Amir Salarpour, Michael Kühr, Siyu Huang, Mohammad Hamad, Sebastian Steinhorst, Habeeb Olufowobi, Mert D. Pesé 
  - Publisher: Clemson University, Technical University of Munich, University of Texas at Arlington
  - Publish Date: 2025.06.13
  - Task: Perception
  - Code: [V2LM](https://github.com/pedram-mohajer/V2LM)
  - Summary:
    - This Paper introduce Vehicle Vision Language Models (V2LMs), fine-tuned VLMs specifically for AV perception task.

- [ReCogDrive: A Reinforced Cognitive Framework for End-to-End Autonomous Driving](https://arxiv.org/abs/2506.08052)
  - Yongkang Li, Kaixin Xiong, Xiangyu Guo, Fang Li, Sixu Yan, Gangwei Xu, Lijun Zhou, Long Chen, Haiyang Sun, Bing Wang, Guang Chen, Hangjun Ye, Wenyu Liu, Xinggang Wang
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2025.06.09
  - Project Page: [ReCogDrive](https://xiaomi-research.github.io/recogdrive/)
  - Code: [ReCogDrive](https://xiaomi-research.github.io/recogdrive/)
  - Task: Planning
  - Datasets: [NAVSIM](https://github.com/autonomousvision/navsim)
  - Summary：
    - ReCogDrive, a novel reinforced cognitive framework for End-to-End Autonomous Driving, with a Vision-Language Model (VLM) and a Diffusion-based Planner enhanced by Reinforcement Learning.
    - ReCogDrive utilizes a three-stage training paradigm, starting with driving pre-training, followed by imitation learning and GRPO reinforcement learning to enhance the planning capabilities of the Vision-Language-Action (VLA) system.

- [STSBench: A Spatio-temporal Scenario Benchmark for Multi-modal Large Language Models in Autonomous Driving](https://arxiv.org/abs/2506.06218)
  - Christian Fruhwirth-Reisinger, Dušan Malić, Wei Lin, David Schinagl, Samuel Schulter, Horst Possegger
  - Publisher:  Graz University of Technology, Christian Doppler Laboratory for Embedded Machine Learning, Johannes Kepler University Linz, Amazon
  - Publish Date: 2025.06.06
  - Task: QA
  - Code: [STSBench](https://github.com/LRP-IVC/STSBench)
  - Dataset: [STSBench](https://huggingface.co/datasets/ivc-lrp/STSBench)
  - Summary:
    - STSBench, a framework for automatic scenario mining from large-scale autonomous driving datasets with rich ground truth annotations.
    - Applied to the NuScenes dataset, present STSnu, the first benchmark that evaluates the spatio-temporal reasoning capabilities of VLMs based on comprehensive 3D perception.

- [Structured Labeling Enables Faster Vision-Language Models for End-to-End Autonomous Driving](https://arxiv.org/abs/2506.05442)
  - Hao Jiang, Chuan Hu, Yukang Shi, Yuan He, Ke Wang, Xi Zhang, Zhipeng Zhang
  - Publisher: Shanghai Jiao Tong University, KargoBot
  - Publish Date: 2025.06.05
  - Task: VQA
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - The paper introduces a structured and concise benchmark dataset, NuScenes-S, which is derived from the NuScenes dataset and contains machine-friendly structured representations.

- [AD-EE: Early Exiting for Fast and Reliable Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2506.05404)
  - Lianming Huang, Haibo Hu, Yufei Cui, Jiacheng Zuo, Shangyu Wu, Nan Guan, Chun Jason Xue
  - Publisher: City University of Hong Kong, McGill University, MBZUAI, Soochow University
  - Publish Date: 2025.06.04
  - Task: Perception, VQA
  - Dataset: [Waymo](https://waymo.com/open/), [corner-case-focused CODA](https://coda-dataset.github.io/)
  - Summary:
    - AD-EE, an Early Exit framework incorporates domain characteristics of autonomous driving and leverages causal inference to identify optimal exit layers.
    - AD-EE propose a Causal Inference-based approach to identify and analyze the optimal early exit layers for enhanced VLM inference.

- [DriveRX: A Vision-Language Reasoning Model for Cross-Task Autonomous Driving](https://arxiv.org/abs/2505.20665)
  - Muxi Diao, Lele Yang, Hongbo Yin, Zhexu Wang, Yejie Wang, Daxin Tian, Kongming Liang, Zhanyu Ma
  - Publisher: Beijing University of Posts and Telecommunications, Zhongguancun Academy, Beihang University
  - Publish Date: 2025.05.27
  - Project Page: [DriveRX](https://pris-cv.github.io/DriveRX/)
  - Task: VQA
  - Summary:
    - AutoDriveRL, a unified training framework that formulates autonomous driving as a structured reasoning process over four core tasks. Each task is independently modeled as a vision-language QA problem and optimized using task-specific reward models, enabling fine-grained reinforcement signals at different reasoning stages.
    - Within this framework, train DriveRX, a cross-task reasoning VLM designed for real-time decision-making.

- [WOMD-Reasoning: A Large-Scale Dataset for Interaction Reasoning in Driving](https://arxiv.org/abs/2407.04281)
  - Yiheng Li, Cunxin Fan, Chongjian Ge, Zhihao Zhao, Chenran Li, Chenfeng Xu, Huaxiu Yao, Masayoshi Tomizuka, Bolei Zhou, Chen Tang, Mingyu Ding, Wei Zhan **ICML 2025**
  - Publisher: UC Berkeley, UCLA, UNC-Chapel Hill, UT Austin
  - Publish Date: 2025.05.25
  - Code: [WOMD-Reasoning](https://github.com/yhli123/WOMD-Reasoning)
  - Dataset: [Waymo Open Motion Dataset](https://waymo.com/open/download)
  - Task: VQA
  - Summary:
    - WOMD-Reasoning is a language annotation dataset built on the Waymo Open Motion Dataset (WOMD), with a focus on describing and reasoning interactions and intentions in driving scenarios.

- [FutureSightDrive: Thinking Visually with Spatio-Temporal CoT for Autonomous Driving](https://arxiv.org/abs/2505.17685)
  - Shuang Zeng, Xinyuan Chang, Mengwei Xie, Xinran Liu, Yifan Bai, Zheng Pan, Mu Xu, Xing Wei
  - Publisher: Alibaba Group, Xi’an Jiaotong University
  - Publish Date: 2025.05.23
  - Task: Generation, Planning
  - Code: [FSDrive](https://github.com/MIV-XJTU/FSDrive)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    -  A spatio-temporal CoT reasoning method that allows the model to enhance trajectory planning by thinking visually from future temporal and spatial dimensions.
    -  A unified pre-training paradigm for visual generation and understanding. 

- [Human-like Semantic Navigation for Autonomous Driving using Knowledge Representation and Large Language Models](https://arxiv.org/abs/2505.16498)
  - Augusto Luis Ballardini, Miguel Ángel Sotelo
  - Publisher: University of Alcal ́a
  - Publish Date: 2025.05.22
  - Task: QA
  - Summary:
    - The paper explores the use of Large Language Models to generate Answer Set Programming rules by translating informal navigation instructions into structured, logicbased reasoning.

- [VL-SAFE: Vision-Language Guided Safety-Aware Reinforcement Learning with World Models for Autonomous Driving](https://arxiv.org/abs/2505.16377)
  - Yansong Qu, Zilin Huang, Zihao Sheng, Jiancong Chen, Sikai Chen, Samuel Labi
  - Publisher: Purdue University, University of Wisconsin-Madison, 
  - Publish Date: 2025.05.22
  - Project Page: [VL-SAFE](https://ys-qu.github.io/vlsafe-website/)
  - Code: [VL-SAFE](https://github.com/ys-qu/vl-safe/tree/main)
  - Task: Framework
  - Summary:
    - VL-SAFE, a world model-based safe RL framework with Vision-Language model (VLM)-as safety guidance paradigm, designed for offline safe policy learning.

- [DriveMoE: Mixture-of-Experts for Vision-Language-Action Model in End-to-End Autonomous Driving](https://arxiv.org/abs/2505.16278)
  - Zhenjie Yang, Yilin Chai, Xiaosong Jia, Qifeng Li, Yuqian Shao, Xuekai Zhu, Haisheng Su, Junchi Yan **CVPR 2026**
  - Publisher: Shanghai Jiao Tong University
  - Publish Date: 2025.05.22
  - Project Pages: [DriveMoE](https://thinklab-sjtu.github.io/DriveMoE/)
  - Code: [DriveMoE](https://github.com/Thinklab-SJTU/DriveMoE)
  - Dataset: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Task: Planning
  - Summary:
    - DriveMoE, a novel MoE-based E2E-AD framework, with a Scene-Specialized Vision MoE and a Skill-Specialized Action MoE.
    - DriveMoE is built upon our Vision-Language-Action (VLA) baseline (originally from the embodied AI field), called Drive-π0.

- [AgentThink: A Unified Framework for Tool-Augmented Chain-of-Thought Reasoning in Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2505.15298)
  - Kangan Qian, Sicong Jiang, Yang Zhong, Ziang Luo, Zilin Huang, Tianze Zhu, Kun Jiang, Mengmeng Yang, Zheng Fu, Jinyu Miao, Yining Shi, He Zhe Lim, Li Liu, Tianbao Zhou, Huang Yu, Yifei Hu, Guang Li, Guang Chen, Hao Ye, Lijun Sun, Diange Yang
  - Publisher: Tsinghua University, McGill University, Xiaomi Corporation, University of Wisconsin – Madison 
  - Publish Date: 2025.06.12
  - Task: VQA
  - Summary:
    - AgentThink, the first framework to integrate dynamic, agent-style tool invocation into vision-language reasoning for autonomous driving tasks.
    - Two-stage training pipeline that combines SFT with GRPO.

- [Extending Large Vision-Language Model for Diverse Interactive Tasks in Autonomous Driving](https://arxiv.org/abs/2505.08725)
  - Zongchuang Zhao, Haoyu Fu, Dingkang Liang, Xin Zhou, Dingyuan Zhang, Hongwei Xie, Bing Wang, Xiang Bai
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Date: 2025.05.13
  - Task: VQA
  - Code: [DriveMonkey](https://github.com/zc-zhao/DriveMonkey)
  - Summary:
    - NuInteract, a large-scale dataset for advancing LVLMs in autonomous driving. With 239K images,34K frames, and over 1.5M image-language pairs across 850 scenes, NuInteract provides dense captions detailing the surrounding environment and 2D/3D annotations for tasks like 2D/3D visual grounding, enabling comprehensive perception, prediction, and planning.
    - DriveMonkey, a flexible framework supporting multiple interactive tasks via user prompts.

- [Towards Human-Centric Autonomous Driving: A Fast-Slow Architecture Integrating Large Language Model Guidance with Reinforcement Learning](https://arxiv.org/abs/2505.06875)
  - Chengkai Xu, Jiaqi Liu, Yicheng Guo, Yuhang Zhang, Peng Hang, Jian Sun
  - Publisher:  Tongji University
  - Publish Date: 2025.05.11
  - Task: Planning
  - Env: [Highway-Env](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary:
    - A “fast-slow” decision-making framework that integrates a Large Language Model (LLM) for high-level instruction parsing with a Reinforcement Learning (RL) agent for low-level real-time decision.

- [Natural Reflection Backdoor Attack on Vision Language Model for Autonomous Driving](https://arxiv.org/abs/2505.06413)
  - Ming Liu, Siyuan Liang, Koushik Howlader, Liwen Wang, Dacheng Tao, Wensheng Zhang
  - Publisher: Iowa State University, National University of Singapore
  - Publish Date: 2025.05.09
  - Task: VQA
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary:
    - It proposes a natural reflection-based backdoor attack targeting VLM systems in autonomous driving scenarios, aiming to induce substantial response delays when specific visual triggers are present.

- [DSDrive: Distilling Large Language Model for Lightweight End-to-End Autonomous Driving with Unified Reasoning and Planning](https://arxiv.org/abs/2505.05360)
  - Wenru Liu, Pei Liu, Jun Ma
  - Publisher: The Hong Kong University of Science and Technology
  - Publish Date: 2025.05.08
  - Task: Planning
  - Video: [DSDrive](https://www.youtube.com/watch?v=op8PzQurugY)
  - Summary:
    - DSDrive, a lightweight E2E AD framework that employs a compact LLM to process multi-modal inputs for explicit reasoning and closed-loop planning. Specifically, we utilize knowledge distillation to empower the compact LLM to undertake the reasoning and planning tasks, thereby improving its overall performance.
    - A novel waypoint-driven dual-head coordination module that bridges high-level reasoning and lowlevel trajectory planning.

- [X-Driver: Explainable Autonomous Driving with Vision-Language Models](https://arxiv.org/abs/2505.05098)
  - Wei Liu, Jiyuan Zhang, Binxiong Zheng, Yufeng Hu, Yingzhan Lin, Zengfeng Zeng
  - Publisher: Harbin Institute of Technology, Baidu Inc
  - Publish Date: 2025.05.08
  - Task: VQA, Planning
  - Dataset: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary:
    - X-Driver, a unified multi-modal large language models(MLLMs) framework designed for closed-loop autonomous driving, leveraging Chain-of-Thought(CoT) and autoregressive modeling to enhance perception and decisionmaking.

- [Seeking to Collide: Online Safety-Critical Scenario Generation for Autonomous Driving with Retrieval Augmented Large Language Models](https://arxiv.org/abs/2505.00972)
  - Yuewen Mei, Tong Nie, Jian Sun, Ye Tian
  - Publisher: Tongji University, The Hong Kong Polytechnic University, 
  - Publish Date: 2025.05.02
  - Task: Generation
  - Dataset: [Waymo](https://waymo.com/open/)
  - Summary:
    - An LLM-based agent framework is proposed to generate interactive and safety-critical scenarios online.
    - A memorization and retrieval mechanism is developed to continuously adapt LLMs to changing scenarios.

- [V3LMA: Visual 3D-enhanced Language Model for Autonomous Driving](https://arxiv.org/abs/2505.00156)
  - Jannik Lübberstedt, Esteban Rivera, Nico Uhlemann, Markus Lienkamp
  - Publisher: Technical University of Munich, Munich Institute of Robotics and Machine Intelligenc
  - Publish Date: 2025.04.30
  - Task: VQA
  - Datasets: [LingoQA](https://github.com/wayveai/LingoQA)
  - Summary:
    - Proposal and evaluation of V3LMA, a novel method that combines the strengths of LLMs and LVLMs to enhance 3D scene understanding in traffic scenarios—without requiring model training or fine-tuning.

- [Enhancing Autonomous Driving Systems with On-Board Deployed Large Language Models](https://arxiv.org/abs/2504.11514)
  - Nicolas Baumann, Cheng Hu, Paviththiren Sivasothilingam, Haotong Qin, Lei Xie, Michele Magno, Luca Benini **RSS 2025**
  - Publisher: ETH Zurich, Zhejiang University
  - Publish Date: 2025.04.15
  - Task: Planning
  - Summary:
    - A hybrid architecture combining low level Model Predictive Controller (MPC) with locally deployed Large Language Models (LLMs) to enhance decision-making and Human Machine Interaction (HMI).

- [NuScenes-SpatialQA: A Spatial Understanding and Reasoning Benchmark for Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2504.03164)
  - Kexin Tian, Jingrui Mao, Yunlong Zhang, Jiwan Jiang, Yang Zhou, Zhengzhong Tu
  - Publisher: Texas A&M University, University of Wisconsin-Madison
  - Publish Date: 2025.04.07
  - Project Page: [NuScenes-SpatialQA](https://taco-group.github.io/NuScenes-SpatialQA/)
  - Task: VQA
  - Summary:
    - NuScenes-SpatialQA, the first large-scale ground-truth-based Question-Answer (QA) benchmark specifically designed to evaluate the spatial understanding and reasoning capabilities of VLMs in autonomous driving.

- [OpenDriveVLA: Towards End-to-end Autonomous Driving with Large Vision Language Action Model](https://arxiv.org/abs/2503.23463)
  - Xingcheng Zhou, Xuyuan Han, Feng Yang, Yunpu Ma, Alois C. Knoll
  - Publisher: Technical University of Munich, Ludwig Maximilian University of Munich
  - Publish Date: 2025.03.30
  - Project Page: [OpenDriveVLA](https://drivevla.github.io/)
  - Code: [OpenDriveVLA](https://github.com/DriveVLA/OpenDriveVLA)
  - Task: VQA, Planning
  - Summary:
    - OpenDriveVLA, a Vision-Language Action (VLA) model designed for end-to-end autonomous driving. 

- [VLM-C4L: Continual Core Dataset Learning with Corner Case Optimization via Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2503.23046)
  - Haibo Hu, Jiacheng Zuo, Yang Lou, Yufei Cui, Jianping Wang, Nan Guan, Jin Wang, Yung-Hui Li, Chun Jason Xue **COLM 2025**
  - Publisher: City University of Hong Kong, Soochow University, McGill University, Hon Hai Research Institute, Mohamed bin Zayed University of Artificial Intelligence
  - Publish Date: 2025.03.29
  - Project Pages: [VLM-C4L](https://vlmc4l.site/)
  - Task: Perception
  - Summary:
    - VLM-C4L, a continual learning framework that introduce Vision-Language Models (VLMs) to dynamically optimize and enhance corner case datasets, and VLM-C4L combines VLM-guided high-quality data extraction with a core data replay strategy, enabling the model to incrementally learn from diverse corner cases while preserving performance on previously routine scenarios, thus ensuring long-term stability and adaptability in real-world autonomous driving.

- [Fine-Grained Evaluation of Large Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2503.21505)
  - Yue Li, Meng Tian, Zhenyu Lin, Jiangtong Zhu, Dechang Zhu, Haiqiang Liu, Zining Wang, Yueyi Zhang, Zhiwei Xiong, Xinhai Zhao
  - Publisher: University of Science and Technology of China, Huawei Noah’s Ark Lab, University of California, Berkeley
  - Publish Date: 2025.03.27
  - Code: [VLADBench](https://github.com/Depth2World/VLADBench)
  - Task: VQA
  - Summary:
    - VLADBench, specifically designed to rigorously evaluate the capabilities of VLMs in AD. VLADBench employes a hierarchical structure that reflects the complex skill set required for reliable driving, progressing from fundamental scene and traffic elements comprehension to advanced reasoning and decision-making.

- [ORION: A Holistic End-to-End Autonomous Driving Framework by Vision-Language Instructed Action Generation](https://arxiv.org/abs/2503.19755)
  - Haoyu Fu, Diankun Zhang, Zongchuang Zhao, Jianfeng Cui, Dingkang Liang, Chong Zhang, Dingyuan Zhang, Hongwei Xie, Bing Wang, Xiang Bai
  - Publisher: Huazhong University of Science and Technology, Xiaomi EV
  - Publish Data: 2025.03.25
  - Task: Planning
  - Project Page: [ORION](https://xiaomi-mlab.github.io/Orion/)
  - Code: [ORION](https://github.com/xiaomi-mlab/Orion)
  - Dataset: [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary:
    - ORION, a hOlistic E2E autonomous dRiving framework by vIsion-language instructed actiON generation. ORION uniquely combines a QT-Former to aggregate long-term history context, a Large Language Model (LLM) for driving scenario reasoning, and a generative planner for precision trajectory prediction.

- [AED: Automatic Discovery of Effective and Diverse Vulnerabilities for Autonomous Driving Policy with Large Language Models](https://arxiv.org/abs/2503.20804)
  - Le Qiu, Zelai Xu, Qixin Tan, Wenhao Tang, Chao Yu, Yu Wang
  - Publisher: Tsinghua University, Beijing Zhongguancun Academy
  - Publish Date: 2025.03.24
  - Task: Planning
  - Env: [Highway-Env](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary:
    - AED, a framework that uses large language models (LLMs) to Automatically discover Effective and Diverse vulnerabilities in autonomous driving policies. 
    - AED first utilize an LLM to automatically design reward functions for RL training.

- [AutoDrive-QA- Automated Generation of Multiple-Choice Questions for Autonomous Driving Datasets Using Large Vision-Language Models](https://arxiv.org/abs/2503.15778)
  - Boshra Khalili, Andrew W.Smyth
  - Publisher: Columbia University
  - Publish Date: 2025.03.20
  - Task: VQA
  - Summary:
    - AutoDrive-QA, Automatic pipeline that converts existing driving QA datasets (including DriveLM, NuScenes-QA, and LingoQA) into a structured multiple-choice question (MCQ) format.

- [RAD: Retrieval-Augmented Decision-Making of Meta-Actions with Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2503.13861)
  - Yujin Wang, Quanfeng Liu, Zhengxin Jiang, Tianyi Wang, Junfeng Jiao, Hongqing Chu, Bingzhao Gao, Hong Chen
  - Publisher: Tongji University, Yale University, University of Texas at Austin
  - Publish Date: 2025.03.18
  - Task: VQA
  - Summary:
    - Propose a retrieval-augmented decision-making (RAD) framework, a novel architecture designed to enhance VLMs’ capabilities to reliably generate meta-actions in autonomous driving scenes.

- [A Framework for a Capability-driven Evaluation of Scenario Understanding for Multimodal Large Language Models in Autonomous Driving](https://arxiv.org/abs/2503.11400)
  - Tin Stribor Sohn, Philipp Reis, Maximilian Dillitzer, Johannes Bach, Jason J. Corso, Eric Sax
  - Publisher: Dr. Ing. h.c. F. Porsche AG, Forschungszentrum Informatik，Hochschule Esslingen, University of Michigan, Karlsruher Institut f ̈ur Technologie  
  - Publish Date: 2025.03.14
  - Task: Evaluation
  - Summary:
    - This paper proposes a holistic framework for a capability-driven evaluation of MLLMs in autonomous driving. The framework structures scenario understanding along the four core capability dimensions semantic, spatial, temporal, and physical.

- [DynRsl-VLM: Enhancing Autonomous Driving Perception with Dynamic Resolution Vision-Language Models](https://arxiv.org/abs/2503.11265)
  - Xirui Zhou, Lianlei Shan, Xiaolin Gui
  - Publisher: Xi’an Jiaotong University, University of Chinese Academy of Sciences
  - Publish Date: 2025.03.14
  - Task: VQA
  - Summary:
    - DynRsl-VLM incorporates a dynamic resolution image input processing approach that captures all entity feature information within an image while ensuring that the image input remains computationally tractable for the Vision Transformer (ViT).

- [SimLingo: Vision-Only Closed-Loop Autonomous Driving with Language-Action Alignment](https://arxiv.org/abs/2503.09594)
  - Katrin Renz, Long Chen, Elahe Arani, Oleg Sinavski **CVPR 2025**
  - Publisher: Wayve, University of T ̈ubingen, T ̈ubingen AI Center
  - Publish Date: 2025.03.12
  - Task: Planning
  - Datasets: [Carla Leadboard V2](https://leaderboard.carla.org/get_started_v2_0/), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
  - Summary:
    - A VLM-based driving model that achieves state-of-the-art driving performance on the official CARLA Leaderboard 2.0 and the local benchmark Bench2Drive in the CARLA simulator. 
    (2) A new task (Action Dreaming), which comes with a methodology to collect instruction-action pairs and a benchmark to evaluate the connection of language and action understanding without having to execute unsafe actions. 
    (3) A generalist model that achieves not only good driving performance but also includes several language related tasks in the same model.

- [CoT-Drive: Efficient Motion Forecasting for Autonomous Driving with LLMs and Chain-of-Thought Prompting](https://arxiv.org/abs/2503.07234)
  - Haicheng Liao, Hanlin Kong, Bonan Wang, Chengyue Wang, Wang Ye, Zhengbing He, Chengzhong Xu, Zhenning Li **IEEE TAI 2025**
  - Publisher: University of Macau, Massachusetts Institute of Technology
  - Publish Date: 2025.03.10
  - Task: VQA
  - Summary:
    - Introduce a teacher-student knowledge distillation strategy to effectively transfer LLMs’ advanced scene understanding capabilities to lightweight language models (LMs), ensuring that CoT-Drive operates in real-time on edge devices while maintaining comprehensive scene understanding and generalization capabilities.

- [Evaluation of Safety Cognition Capability in Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2503.06497)
  - Enming Zhang, Peizhe Gong, Xingyuan Dai, Yisheng Lv, Qinghai Miao
  - Publisher: University of Chinese Academy of Sciences, 
  - Publish Date: 2025.03.09
  - Code: [SCD-Bench](https://github.com/EMZucas/SCD-Bench)
  - Task: Evaluation
  - Summary:
    - Propose a novel evaluation method: Safety Cognitive Driving Benchmark (SCD-Bench) and debelop the Autonomous Driving Image-Text Annotation System (ADA).

- [VLM-E2E: Enhancing End-to-End Autonomous Driving with Multimodal Driver Attention Fusion](https://arxiv.org/abs/2502.18042)
  - Pei Liu, Haipeng Liu, Haichao Liu, Xin Liu, Jinxin Ni, Jun Ma
  - Publisher: The Hong Kong University of Science and Technology (Guangzhou), Li Auto Inc., Xiamen University, The Hong Kong University of Science and Technology
  - Publish Date: 2025.02.25
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - VLME2E, a novel framework that uses the VLMs to enhance training by providing attentional cues.
    - Integrates textual representations into Bird’s-Eye-View (BEV) features for semantic supervision, which enables the model to learn richer feature representations that explicitly capture the driver’s attentional semantics.

- [CurricuVLM: Towards Safe Autonomous Driving via Personalized Safety-Critical Curriculum Learning with Vision-Language Models](https://arxiv.org/abs/2502.15119)
  - Zihao Sheng, Zilin Huang, Yansong Qu, Yue Leng, Sruthi Bhavanam, Sikai Chen
  - Publisher: University of Wisconsin-Madison, Purdue University
  - Publish Date: 2025.02.21
  - Task: Planning
  - Project Page: [CurricuVLM](https://zihaosheng.github.io/CurricuVLM/)
  - Datasets: [MetaDrive](https://github.com/metadriverse/metadrive), [Waymo](https://waymo.com/open/)
  - Summary:
    - CurricuVLM, a novel framework that leverages Vision-Language Models (VLMs) to enable personalized curriculum learning for autonomous driving agents.
    - CurricuVLM is the first work to utilize VLMs for dynamic curriculum generation in closed-loop autonomous driving training.

- [V2V-LLM: Vehicle-to-Vehicle Cooperative Autonomous Driving with Multi-Modal Large Language Models](https://arxiv.org/abs/2502.09980)
  - Hsu-kuang Chiu, Ryo Hachiuma, Chien-Yi Wang, Stephen F. Smith, Yu-Chiang Frank Wang, Min-Hung Chen
  - Publisher: NVIDIA, Carnegie Mellon University
  - Publish Date: 2025.02.14
  - Task: VQA
  - Summary:
    - Create and introduce the V2V-QA dataset to support the development and evaluation of LLM-based approaches to end-to-end cooperative autonomous driving.
    - Propose a baseline method V2V-LLM for cooperative autonomous driving to provide an initial benchmark for V2V-QA.

- [Occ-LLM: Enhancing Autonomous Driving with Occupancy-Based Large Language Models](https://arxiv.org/abs/2502.06419)
  - Tianshuo Xu, Hao Lu, Xu Yan, Yingjie Cai, Bingbing Liu, Yingcong Chen **ICRA 2025**
  - Publisher: Hong Kong University of Science and Technology (Guangzhou), Huawei Noah’s Ark
Lab
  - Publish Date: 2025.02.10
  - Task: Perception, Planning
  - Dataset: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - Introduce an occupancy-based large language model (Occ-LLM) for autonomous driving, demonstrating superior scene comprehension.

- [INSIGHT: Enhancing Autonomous Driving Safety through Vision-Language Models on Context-Aware Hazard Detection and Edge Case Evaluation](https://arxiv.org/abs/2502.00262)
  - Dianwei Chen, Zifan Zhang, Yuchen Liu, Xianfeng Terry Yang
  - Publisher: University of Maryland, North Carolina State University
  - Publish Date: 2025.02.01
  - Task: VQA
  - Summary:
    - INSIGHT (Integration of Semantic and Visual Inputs for Generalized Hazard Tracking), a hierarchical vision-language model (VLM) framework designed to enhance hazard detection and edge-case evaluation.

- [LLM-attacker: Enhancing Closed-loop Adversarial Scenario Generation for Autonomous Driving with Large Language Models](https://arxiv.org/abs/2501.15850)
  - Yuewen Mei, Tong Nie, Jian Sun, Ye Tian  **IEEE TITS 2025**
  - Publisher: Tongji University, The Hong Kong Polytechnic University
  - Publish Date: 2025.01.27
  - Viddeo: [LLM-attacker](https://drive.google.com/file/d/15rROV_8LUcc2jXSuSNBHVOHMCFKSn__B/view)
  - Task: Generation
  - Dataset: [MetaDrive](https://github.com/metadriverse/metadrive), [Waymo](https://waymo.com/open/)
  - Summary:
    - LLM-attacker: a closedloop adversarial scenario generation framework leveraging large
language models (LLMs).

- [Black-Box Adversarial Attack on Vision Language Models for Autonomous Driving](https://arxiv.org/abs/2501.13563)
  - Lu Wang, Tianyuan Zhang, Yang Qu, Siyuan Liang, Yuwei Chen, Aishan Liu, Xianglong Liu, Dacheng Tao
  - Publisher: Beihang University, National University of Singapore, Aviation Industry Development Research Center of China, Nanyang Technological University
  - Publish Date: 2025.01.23
  - Task: VQA
  - Summary:
    - Cascading Adversarial Disruption (CAD) first introduces Decision Chain Disruption, which targets low-level reasoning breakdown by generating and injecting deceptive semantics, ensuring the perturbations remain effective across the entire decision-making chain.

- [Distilling Multi-modal Large Language Models for Autonomous Driving](https://arxiv.org/abs/2501.09757)
  - Deepti Hegde, Rajeev Yasarla, Hong Cai, Shizhong Han, Apratim Bhattacharyya, Shweta Mahajan, Litian Liu, Risheek Garrepalli, Vishal M. Patel, Fatih Porikli
  - Publisher: Johns Hopkins University, Qualcomm AI Research
  - Publish Date: 2025.01.16
  - Task: Planning
  - Summary:
    - DiMA, an end-to-end autonomous driving framework that distills knowledge from an MLLM to a vision-based planner to ensure robustness to long-tail events while maintaining efficiency.
    - Propose a distillation task along with the following surrogate tasks to align the objectives of the vision-based planner and the MLLM: (i) masked token reconstruction (ii) future token prediction (iii) scene editing.

- [Modeling Language for Scenario Development of Autonomous Driving Systems](https://arxiv.org/abs/2501.09319)
  - Toshiaki Aoki, Takashi Tomita, Tatsuji Kawai, Daisuke Kawakami, Nobuo Chida
  - Publisher: JAIST, Kochi University, Mitsubishi Electric Corporation
  - Publish Date: 2025.01.16
  - Task: Development
  - Summary:
    - This study introduces a notation called the car position diagram (CPD). The CPD allows for the concise representation of numerous scenarios and is particularly suitable for scenario analysis and design.

- [Application of Vision-Language Model to Pedestrians Behavior and Scene Understanding in Autonomous Driving](https://arxiv.org/abs/2501.06680)
  - Haoxiang Gao, Yu Zhao
  - Publisher: Motional AD LLC, University of Toronto
  - Publish Date: 2025.01.12
  - Task: VQA
  - Summary:
    - Analyze effective knowledge distillation of LLM semantic labels to smaller Vision networks, which can be used for the semantic representation of complex scenes for downstream decision-making for planning and control.

- [DriVLM: Domain Adaptation of Vision-Language Models in Autonomous Driving](https://arxiv.org/abs/2501.05081)
  - Xuran Zheng, Chang D. Yoo
  - Publisher: KAIST
  - Publish Date: 2025.01.09
  - Task: VQA
  - Summary:
    - Explore the utility of small-scale MLLMs and applied small-scale MLLMs to the field of autonomous driving.

- [Vision-Language Models for Autonomous Driving: CLIP-Based Dynamic Scene Understanding](https://arxiv.org/abs/2501.05566)
  - Mohammed Elhenawy, Huthaifa I. Ashqar, Andry Rakotonirainy, Taqwa I. Alhadidi, Ahmed Jaber, Mohammad Abu Tami
  - Publisher: Queensland University of Technology, Arab American University, Columbia University
  - Publish Date: 2025.01.09
  - Task: Scene Understanding
  - Summary:
    - This study developed a dynamic scene retrieval system using Contrastive Language–Image Pretraining (CLIP) models, which can be optimized for real-time deployment on edge devices.

- [Are VLMs Ready for Autonomous Driving? An Empirical Study from the Reliability, Data, and Metric Perspectives](https://arxiv.org/abs/2501.04003)
  - Shaoyuan Xie, Lingdong Kong, Yuhao Dong, Chonghao Sima, Wenwei Zhang, Qi Alfred Chen, Ziwei Liu, Liang Pan **ICCV 2025**
  - Project Page: [DriveBench](https://drive-bench.github.io)
  - Code: [DriveBench](https://github.com/drive-bench/toolkit)
  - HuggingFace: [DriveBench](https://huggingface.co/datasets/drive-bench/arena)
  - Publish Date: 2025.01.07
  - Task: Benchmark
  - Summary:
    - DriveBench, a benchmark dataset designed to evaluate VLM reliability across 17 settings (clean, corrupted, and text-only inputs), encompassing 19, 200 frames, 20, 498 question-answer pairs, three question types, four mainstream driving tasks, and a total of 12 popular VLMs.

- [Generating Traffic Scenarios via In-Context Learning to Learn Better Motion Planner](https://arxiv.org/abs/2412.18086)
  - Aizierjiang Aiersilan **AAAI 2025 Oral**
  - Publisher: University of Macau
  - Publish Date: 2024.12.24
  - Task: Generation
  - Env : [CARLA](https://carla.org/)
  - Project Pages: [AutoSceneGen](https://ezharjan.github.io/AutoSceneGen/)
  - Code: [AutoSceneGen](https://github.com/Ezharjan/AutoSceneGen)
  - Summary:
    - A universal, general, and cost-effective framework, “AutoSceneGen”, is proposed to automatically enhance the heterogeneity of traffic scenarios through scenario descriptions, thereby accelerating the simulation and testing process.

- [Large Language Model guided Deep Reinforcement Learning for Decision Making in Autonomous Driving](https://arxiv.org/abs/2412.18511)
  - Hao Pang, Zhenpo Wang, Guoqiang Li
  - Publisher: Beijing Institute of Technology
  - Publish Date: 2024.12.24
  - Task: Planning
  - Code: [LGDRL](https://github.com/bitmobility/LGDRL)
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary:
    - Propose a novel large language model (LLM) guided deep reinforcement learning (LGDRL) framework for addressing the decision-making problem of autonomous vehicles. Within this framework, an LLM-based driving expert is integrated into the DRL to provide intelligent guidance for the learning process of DRL.

- [Application of Multimodal Large Language Models in Autonomous Driving](https://arxiv.org/abs/2412.16410)
  - Md Robiul Islam
  - Publisher: William & Mary
  - Publish Date: 2025.12.21
  - Task: VQA
  - Summary:
    - Conduct a Virtual Question Answering (VQA) dataset to fine-tune the model and address problems with the poor performance of MLLM on AD.

- [VLM-RL: A Unified Vision Language Models and Reinforcement Learning Framework for Safe Autonomous Driving](https://arxiv.org/abs/2412.15544)
  - Zilin Huang, Zihao Sheng, Yansong Qu, Junwei You, Sikai Chen
  - Publisher: University of Wisconsin-Madison, Purdue University,
  - Publish Date: 2024.12.20
  - Task: Reward Design
  - Project Page: [VLM-RL](https://www.huang-zilin.com/VLM-RL-website/)
  - Summary:
    - VLM-RL, a unified framework that integrates pre-trained Vision-Language Models (VLMs) with RL to generate reward signals using image observation and natural language goals.

- [AutoTrust: Benchmarking Trustworthiness in Large Vision Language Models for Autonomous Driving](https://arxiv.org/abs/2412.15206)
  - Shuo Xing, Hongyuan Hua, Xiangbo Gao, Shenzhe Zhu, Renjie Li, Kexin Tian, Xiaopeng Li, Heng Huang, Tianbao Yang, Zhangyang Wang, Yang Zhou, Huaxiu Yao, Zhengzhong Tu
  - Publisher: Texas A&M University, University of Toronto, University of Michigan, University of Wisconsin-Madison, University of Maryland, University of Texas at Austin, University of North Carolina at Chapel Hill
  - Publish Date: 2024.12.19
  - Task: VQA
  - Code: [AutoTrust](https://github.com/taco-group/AutoTrust)
  - Leaderboard: [AutoTrust](https://taco-group.github.io/AutoTrust/)
  - Summary:
    - AutoTrust is a groundbreaking benchmark designed to assess the trustworthiness of DriveVLMs. This work aims to enhance public safety by ensuring DriveVLMs operate reliably across critical dimensions.

- [VLM-AD: End-to-End Autonomous Driving through Vision-Language Model Supervision](https://arxiv.org/abs/2412.14446)
  - Yi Xu, Yuxin Hu, Zaiwei Zhang, Gregory P. Meyer, Siva Karthik Mustikovela, Siddhartha Srinivasa, Eric M. Wolff, Xin Huang
  - Publisher: Cruise LLC, Northeastern University
  - Publish Date: 2024.12.19
  - Task: Planning
  - Dataset: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - VLM-AD, a method that leverages vision-language models (VLMs) as teachers to enhance training by providing additional supervision that incorporates unstructured reasoning information and structured action labels.

- [RAC3: Retrieval-Augmented Corner Case Comprehension for Autonomous Driving with Vision-Language Models](https://arxiv.org/abs/2412.11050)
  - Yujin Wang, Quanfeng Liu, Jiaqi Fan, Jinlong Hong, Hongqing Chu, Mengjian Tian, Bingzhao Gao, Hong Chen
  - Publisher: Tongji University, Shenzhen Technology University
  - Publish Date: 2024.12.15
  - Task: VQA
  - Datasets: [CODA-LM](https://coda-dataset.github.io/coda-lm/)
  - Summary:
    - RAC3, a novel framework designed to enhance the performance of VLMs in corner case comprehension.
    - RAC3 integrates a frequencyspatial fusion (FSF) image encoder, a cross-modal alignment training method for embedding models with hard and semihard negative mining, and a fast querying and retrieval pipeline based on K-Means clustering and hierarchical navigable small world (HNSW) indexing.

- [WiseAD: Knowledge Augmented End-to-End Autonomous Driving with Vision-Language Model](https://arxiv.org/abs/2412.09951)
  - Songyan Zhang, Wenhui Huang, Zihui Gao, Hao Chen, Chen Lv
  - Publisher: Nanyang Technology University, Zhejiang University
  - Publish Date: 2024.12.13
  - Task: Planning
  - Summary:
    - Investigate the effects of the depth and breadth of fundamental driving knowledge on closed-loop trajectory planning and introduce WiseAD, a specialized VLM tailored for end-to-end autonomous driving capable of driving reasoning, action justification, object recognition, risk analysis, driving suggestions, and trajectory planning across diverse scenarios.

- [PKRD-CoT: A Unified Chain-of-thought Prompting for Multi-Modal Large Language Models in Autonomous Driving](https://arxiv.org/abs/2412.02025)
  - Xuewen Luo, Fan Ding, Yinsheng Song, Xiaofeng Zhang, Junnyong Loo **ICONIP 2024**
  - Publisher: Monash University Malaysia
  - Task: QA, Prompt Engineer
  - Publish Date: 2024.12.02
  - Summary:
    - PKRD-CoT is constructed based on the four fundamental capabilities of autonomous driving—perception, knowledge, reasoning, and decision-making.

- [Visual Adversarial Attack on Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2411.18275)
  - Tianyuan Zhang, Lu Wang, Xinwei Zhang, Yitong Zhang, Boyi Jia, Siyuan Liang, Shengshan Hu, Qiang Fu, Aishan Liu, Xianglong Liu
  - Publisher: Beihang University, National University of Singapore, Huazhong University of Science and Technology
  - Task: VQA
  - Publish Date: 2024.11.27
  - Summary:
    - ADvLM, the first visual adversarial attack framework specifically designed for VLMs in AD.
    - Semantic-Invariant Induction in the textual domain and Scenario-Associated Enhancement in the visual domain, ensuring attack effectiveness across varied instructions and sequential viewpoints.

- [Explanation for Trajectory Planning using Multi-modal Large Language Model for Autonomous Driving](https://arxiv.org/abs/2411.09971)
  - Shota Yamazaki, Chenyu Zhang, Takuya Nanri, Akio Shigekane, Siyuan Wang, Jo Nishiyama, Tao Chu, Kohei Yokosawa **ECCV 2024 VCAD Workshop**
  - Publisher: Nissan Motor Co., Ltd, 
  - Publish Date: 2024.11.15
  - Task: VQA
  - Summary:
    - Propose a reasoning model that takes future planning trajectories of the ego vehicle as input to generate reasoning text.

- [Integrating Object Detection Modality into Visual Language Model for Enhanced Autonomous Driving Agent](https://arxiv.org/abs/2411.05898)
  - Linfeng He, Yiming Sun, Sihao Wu, Jiaxu Liu, Xiaowei Huang **NeurIPS 2024 SafeGenAI Workshop**
  - Publisher: University of Liverpool,  University of Nottingham
  - Publish Date: 2024.11.08
  - Task: Precption
  - Dataset: [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary:
    - Extend the Llama-Adapter architecture by incorporating a YOLOS-based detection network alongside the CLIP perception network, addressing limitations in object detection and localisation.

- [Senna: Bridging Large Vision-Language Models and End-to-End Autonomous Driving](https://arxiv.org/abs/2410.22313)
  - Bo Jiang, Shaoyu Chen, Bencheng Liao, Xingyu Zhang, Wei Yin, Qian Zhang, Chang Huang, Wenyu Liu, Xinggang Wang
  - Publisher: Huazhong University of Science and Technology
  - Publish Date: 2024.10.29
  - Task: VQA, Planning
  - Code: [Senna](https://github.com/hustvl/Senna)
  - Dataset: [nuScenes](https://www.nuscenes.org/nuscenes), [DriveX]()
  - Summary:
    - Senna, an autonomous driving system that integrates an LVLM with an end-to-end model, achieving structured planning from high-level decisions to low-level trajectory prediction.

- [Words to Wheels: Vision-Based Autonomous Driving Understanding Human Language Instructions Using Foundation Models](https://arxiv.org/abs/2410.10577)
  - Chanhoe Ryu, Hyunki Seong, Daegyu Lee, Seongwoo Moon, Sungjae Min, D.Hyunchul Shim
  - Publisher: KAIST, ETRI
  - Publish Date: 2024.10.14
  - Task: VQA
  - Summary:
    - Introduce an innovative application of foundation models, enabling Unmanned Ground Vehicles (UGVs) equipped with an RGB-D camera to navigate to designated destinations based on human language instructions.

- [CANVAS: Commonsense-Aware Navigation System for Intuitive Human-Robot Interaction](https://arxiv.org/abs/2410.01273)
  - Suhwan Choi, Yongjun Cho, Minchan Kim, Jaeyoon Jung, Myunchul Joe, Yubeen Park, Minseo Kim, Sungwoong Kim, Sungjae Lee, Hwiseong Park, Jiwan Chung, Youngjae Yu
  - Publisher: MAUM.AI, Yonsei University
  - Publish Date: 2024.10.02
  - Project Page: [CANVAS](https://worv-ai.github.io/canvas/)
  - Code: [CANVAS](https://github.com/worv-ai/canvas)
  - Task: Planning
  - Datasets: [COMMAND](https://huggingface.co/datasets/maum-ai/COMMAND)
  - Summary:
    - CANVAS is a novel framework for commonsense-aware robot navigation that excels in both simulated and real-world environments.

- [LeGEND: A Top-Down Approach to Scenario Generation of Autonomous Driving Systems Assisted by Large Language Models](https://arxiv.org/abs/2409.10066)
  - Shuncheng Tang, Zhenya Zhang, Jixiang Zhou, Lei Lei, Yuan Zhou, Yinxing Xue **ASE 2024**
  - Publisher: University of Science and Technology of China, Kyushu University, Zhejiang Sci-Tech University
  - Task: Generation
  - Publish Date: 2024.09.16
  - Code: [LeGEND](https://github.com/MayDGT/LeGEND)
  - Summary:
    - LeGEND, a top-down scenario generation approach that can achieve both criticality and diversity of scenarios.
    - Devise a two-stage transformation, by using an intermediate language, from accident reports to logical scenarios; so, LeGEND involves two LLMs, each in charge of one different stage.
    - Implement LeGEND and demonstrate its effectiveness on Apollo, and we detect 11 types of critical concrete scenarios that reflect different aspects of system defects.

- [MiniDrive: More Efficient Vision-Language Models with Multi-Level 2D Features as Text Tokens for Autonomous Driving](https://arxiv.org/abs/2409.07267)
  - Enming Zhang, Xingyuan Dai, Yisheng Lv, Qinghai Miao
  - Publisher: University of Chinese Academy of Sciences, CASIA
  - Task: QA
  - Publish Date: 2024.09.14
  - Code: [MiniDrive](https://github.com/EMZucas/minidrive)
  - Summary:
    - MiniDrive addresses the challenges of efficient deployment and real-time response in VLMs for autonomous driving systems. It can be fully trained simultaneously on an
    RTX 4090 GPU with 24GB of memory.
    - Feature Engineering Mixture of Experts (FE-MoE) addresses the challenge of efficiently encoding 2D features from multiple perspectives into text token embeddings, effectively reducing the number of visual feature tokens and minimizing feature redundancy.
    - Dynamic Instruction Adapter through a residual structure, which addresses the problem of fixed visual tokens for the same image before being input into the language model.

- [Hint-AD: Holistically Aligned Interpretability in End-to-End Autonomous Driving](https://arxiv.org/abs/2409.06702)
  - Kairui Ding, Boyuan Chen, Yuchen Su, Huan-ang Gao, Bu Jin, Chonghao Sima, Wuqiang Zhang, Xiaohui Li, Paul Barsch, Hongyang Li, Hao Zhao **CoRL 2024**
  - Publisher: Institute for AI Industry Researc, Mercedes-Benz Group China Ltd, Tsinghua University, Shanghai AI Lab 
  - Publish Date: 2024.09.10
  - Project Page: [Hint-AD](https://air-discover.github.io/Hint-AD/)
  - Task: VQA
  - Summary:
   - Hint-AD, an integrated AD-language system that generates language aligned with the holistic perception-prediction-planning outputs of the AD model. By incorporating the intermediate outputs and a holistic token mixer sub-network for effective feature adaptation, Hint-AD achieves desirable accuracy, achieving state-of-the-art results in driving language tasks including driving explanation, 3D dense captioning, and command prediction.
   - Contribute a human-labeled driving explanation dataset, Nu-X on nuScenesto address the lack of driving explanation data on this widely-used AD dataset.

- [OccLLaMA: An Occupancy-Language-Action Generative World Model for Autonomous Driving](https://arxiv.org/abs/2409.03272)
  - Julong Wei, Shanshuai Yuan, Pengfei Li, Qingda Hu, Zhongxue Gan, Wenchao Ding
  - Publisher: Fudan University, Tsinghua University
  - Task: Perception(Occ) + Reasoning
  - Publish Date: 2024.09.05
  - Summary:
    - OccLLaMA, a unified 3D occupancy-language-action generative world model, which unifies VLA-related tasks including but not limited to scene understanding, planning, and 4D occupancy forecasting.
    - A novel scene tokenizer(VQVAE-like architecture) that efficiently discretize and reconstruct Occ scenes, considering sparsity and classes imbalance.

- [ContextVLM: Zero-Shot and Few-Shot Context Understanding for Autonomous Driving using Vision Language Models](https://arxiv.org/abs/2409.00301)
  - Shounak Sural, Naren, Ragunathan Rajkumar **ITSC 2024**
  - Publisher: Carnegie Mellon University
  - Task: Context Recognition
  - Code: [ContextVLM](https://github.com/ssuralcmu/ContextVLM)
  - Publish Date: 2024.08.30
  - Summary:
    - DrivingContexts, a large publicly-available datasetwith a combination of hand-annotated and machine annnotated labels to improve VLMs for better context recognition.
    - ContextVLM uses vision-language models to detect contexts using zero- and few-shot approaches.

- [DriveGenVLM: Real-world Video Generation for Vision Language Model based Autonomous Driving](https://arxiv.org/abs/2408.16647)
  - Yongjie Fu, Anmol Jain, Xuan Di, Xu Chen, Zhaobin Mo **IAVVC 2024**
  - Publisher: Columbia University
  - Task: Generation
  - Dataset: [Waymo open dataset](https://waymo.com/open/)
  - Publish Date: 2024.08.29
  - Summary:
    - DriveGenVLM employ a video generation framework based on Denoising Diffusion Probabilistic Models to create realistic video sequences that mimic real-world dynamics.
    - The videos generated are then evaluated for their suitability in Visual Language Models (VLMs) using a pre-trained model called Efficient In-context Learning on Egocentric Videos (EILEV). 

- [Edge-Cloud Collaborative Motion Planning for Autonomous Driving with Large Language Models](https://arxiv.org/abs/2408.09972)
  - Jiao Chen, Suyan Dai, Fangfang Chen, Zuohong Lv, Jianhua Tang
  - Publisher: South China University of Technology, Pazhou Lab
  - Task: Planning + QA
  - Project Page: [EC-Drive](https://sites.google.com/view/ec-drive)
  - Publish Date: 2024.08.19
  - Summary:
    - EC-Drive, a novel edge-cloud collaborative autonomous driving system.

- [V2X-VLM: End-to-End V2X Cooperative Autonomous Driving Through Large Vision-Language Models](https://arxiv.org/abs/2408.09251)
  - Junwei You, Haotian Shi, Zhuoyu Jiang, Zilin Huang, Rui Gan, Keshu Wu, Xi Cheng, Xiaopeng Li, Bin Ran
  - Publisher: University of Wisconsin-Madison, Nanyang Technological University, Texas A&M University, Cornell University
  - Task: Planning
  - Projcet Page: [V2X-VLM](https://zilin-huang.github.io/V2X-VLM-website/)
  - Code: [V2X-VLM](https://github.com/zilin-huang/V2X-VLM)
  - Dataset: [DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X)
  - Publish Date: 2024.08.09
  - Summary:
    - V2X-VLM, a large vision-language model empowered E2E VICAD framework, which improves the ability of autonomous vehicles to navigate complex traffic scenarios through advanced multimodal understanding and decision-making.
    - A contrastive learning technique is employed to refine the model’s ability to distinguish between relevant and irrelevant features, which ensures that the model learns robust and discriminative representations of specific driving environments, leading to improved accuracy in trajectory planning in V2X cooperation scenarios.

- [AgentsCoMerge: Large Language Model Empowered Collaborative Decision Making for Ramp Merging](https://arxiv.org/abs/2408.03624)
  - Senkang Hu, Zhengru Fang, Zihan Fang, Yiqin Deng, Xianhao Chen, Yuguang Fang, Sam Kwong **IEEE TMC**
  - Publisher: City University of Hong Kong, The University of Hong Kong, Lingnan University
  - Task: Multi Agent Planning
  - Publish Date: 2024.08.07
  - Summary:
    - AgentsCoMerge, a large language model empowered collaborative decision making for ramp merging. It includes observation, planning, communication, and reinforcement training modules. Experiments demonstrate its effectiveness in improving multi-agent collaboration and efficiency.

- [VLM-MPC: Model predictive controller augmented vision language model for autonomous driving](https://www.sciencedirect.com/science/article/pii/S0968090X25004917)
  - Keke Long, Haotian Shi, Jiaxi Liu, Chaowei Xiao, Xiaopeng Li **Transportation Research Part C: Emerging Technologies, 183, 105487 (2026)**
  - Publisher: University of Wisconsin-Madison, Tongji University
  - Task: Planning and Control
  - Publish Date: 2024.08.09 (preprint); 2026.02 (journal)
  - Preprint: [arXiv:2408.04821](https://arxiv.org/abs/2408.04821)
  - Code: [VLM-MPC](https://github.com/Keke-Long/VLM-MPC)
  - Summary:
    - VLM-MPC couples VLM-generated driving parameters with asynchronous model predictive control that accounts for engine lag in closed-loop autonomous driving.
    - The upper-level VLM sets desired speed and headway from visual and contextual inputs; the lower-level MPC executes vehicle control and returns state feedback.


- [SimpleLLM4AD: An End-to-End Vision-Language Model with Graph Visual Question Answering for Autonomous Driving](https://arxiv.org/abs/2407.21293)
  - Peiru Zheng, Yun Zhao, Zhan Gong, Hong Zhu, Shaohua Wu **IEIT Systems**
  - Publisher: University of Wisconsin-Madison
  - Task: QA
  - Publish Date: 2024.07.31
  - Summary:
    - SimpleLLM4AD reimagines the traditional autonomous driving pipeline by structuring the task into four interconnected stages: perception, prediction, planning, and behavior. 
    - Each stage is framed as a series of visual question answering (VQA) pairs, which are interlinked to form a Graph VQA (GVQA). This graph-based structure allows the system to reason about each VQA pair systematically, ensuring a coherent flow of information and decision-making from perception to action.

- [Testing Large Language Models on Driving Theory Knowledge and Skills for Connected Autonomous Vehicles](https://arxiv.org/abs/2407.17211)
  - Zuoyin Tang, Jianhua He, Dashuai Pei, Kezhong Liu, Tao Gao
  - Publisher: Aston University, Essex University, Wuhan University of Technology, Chang’An University
  - Task: Evaluation
  - Publish Date: 2024.07.24
  - Data: [UK Driving Theory Test Practice Questions and Answers](https://www.drivinginstructorwebsites.co.uk/uk-driving-theory-test-practice-questions-and-answers)
  - Summary:
    - Design and run driving theory tests for several proprietary LLM models (OpenAI GPT models, Baidu Ernie and Ali QWen) and open-source LLM models (Tsinghua MiniCPM-2B and MiniCPM-Llama3-V2.5) with more than 500 multiple-choices theory test questions.

- [KoMA: Knowledge-driven Multi-agent Framework for Autonomous Driving with Large Language Models](https://arxiv.org/abs/2407.14239)
  - Kemou Jiang, Xuan Cai, Zhiyong Cui, Aoyong Li, Yilong Ren, Haiyang Yu, Hao Yang, Daocheng Fu, Licheng Wen, Pinlong Cai
  - Publisher: Beihang University, Johns Hopkins University, Shanghai Artificial Intelligence Laboratory
  - Task: Multi Agent Planning
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Project Page: [KoMA](https://jkmhhh.github.io/KoMA/)
  - Publish Date: 2024.07.19
  - Summary:
    - Introduce a knowledge-driven autonomous driving framework KoMA that incorporates multiple agents empowered by LLMs, comprising five integral modules: Environment, Multi-agent Interaction, Multi-step Planning, Shared Memory, and Ranking-based Reflection. 

- [WOMD-Reasoning: A Large-Scale Language Dataset for Interaction and Driving Intentions Reasoning](https://arxiv.org/abs/2407.04281)
  - Yiheng Li, Chongjian Ge, Chenran Li, Chenfeng Xu, Masayoshi Tomizuka, Chen Tang, Mingyu Ding, Wei Zhan
  - Publisher: UC Berkeley, UT Austin
  - Task: Dataset + Reasoning
  - Publish Date: 2024.07.05
  - Datasets: [WOMD-Reasoning](https://waymo.com/open/download)
  - Summary:
    - WOMD-Reasoning, a language dataset centered on interaction descriptions and reasoning. It provides extensive insights into critical but previously overlooked interactions induced by traffic rules and human intentions.
    - Develop an automatic language labeling pipeline, leveraging a rule-based translator to interpret motion data into language descriptions, and a set of manual prompts for ChatGPT to generate Q&A pairs. 

- [Exploring the Potential of Multi-Modal AI for Driving Hazard Prediction](https://ieeexplore.ieee.org/document/10568360)
  - Korawat Charoenpitaks, Van-Quang Nguyen, Masanori Suganuma, Masahiro Takahashi, Ryoma Niihara, Takayuki Okatani **IEEE TIV 2024**
  - Publisher: Tohoku University, RIKEN Center for AIP, DENSO CORPORATION
  - Task: Prediction
  - Code: [DHPR](https://github.com/DHPR-dataset/DHPR-dataset)
  - Publish Date: 2024.06.21
  - Summary:
    - DHPR (Driving Hazard Prediction and Reasoning) dataset, consists of 15K dashcam images of street scenes, and each image is associated with a tuple containing car speed, a hypothesized hazard description, and visual entities present in the scene.
    - Present several baseline methods and evaluate their performance. 

- [Asynchronous Large Language Model Enhanced Planner for Autonomous Driving](https://arxiv.org/abs/2406.14556)
  - Yuan Chen, Zi-han Ding, Ziqin Wang, Yan Wang, Lijun Zhang, Si Liu  **ECCV 2024**
  - Publisher: Beihang University, Tsinghua University
  - Task: Planning
  - Publish Date: 2024.06.20
  - Code: [AsyncDriver](https://github.com/memberRE/AsyncDriver)
  - Datasets: [nuPlan Closed-Loop Reactive Hard20](https://www.nuscenes.org/nuplan)
  - Summary:
    - AsyncDriver, a novel asynchronous LLM-enhanced framework, in which the inference frequency of LLM is controllable and can be decoupled from that of the real-time planner.
    - Adaptive Injection Block, which is model-agnostic and can easily integrate scene-associated instruction features into any transformer based
    real-time planner, enhancing its ability in comprehending and following series of language-based routing instructions.
    - Compared with existing methods, our approach demonstrates superior closedloop evaluation performance in nuPlan’s challenging scenarios.

- [A Superalignment Framework in Autonomous Driving with Large Language Models](https://arxiv.org/abs/2406.05651)
  - Xiangrui Kong, Thomas Braunl, Marco Fahmi, Yue Wang
  - Publisher: University of Western Australia, Queensland Government, Brisbane, Queensland University of Technology
  - Task: QA
  - Publish Date: 2024.06.09
  - Summary
    - Propose a secure interaction framework for LLMs to effectively audit data interacting with cloud-based LLMs.
    - Analyze 11 autonomous driving methods based on large language models, including driving safety, token usage, privacy, and consistency with human values.
    - Evaluate the effectiveness of driving prompts in the nuScenesQA dataset and compare different results between gpt-35-turbo and llama2-70b LLM backbones.

- [PlanAgent: A Multi-modal Large Language Agent for Closed-loop Vehicle Motion Planning](https://arxiv.org/abs/2406.01587)
  - Yupeng Zheng, Zebin Xing, Qichao Zhang, Bu Jin, Pengfei Li, Yuhang Zheng, Zhongpu Xia, Kun Zhan, Xianpeng Lang, Yaran Chen, Dongbin Zhao
  - Publisher: Chinese Academy of Sciences, Beijing University of Posts and Telecommunications, Beihang University, Tsinghua University, Li Auto
  - Task: Planning
  - Publish Date: 2024.06.04
  - Summary:
    - PlanAgent is the first closed-loop mid-to-mid(use bev, no raw sensor) autonomous driving planning agent system based on a Multi-modal Large Language Model.
    - Propose an efficient Environment Transformation module that extracts multi-modal information inputs with lanegraph representation.
    - Design a Reasoning Engine module that introduces a hierarchical chain-of-thought (CoT) to instruct MLLM to generate planner code and a Reflection module that combines simulation and scoring to filter out unreasonable proposals generated by the MLLM.

- [ChatScene: Knowledge-Enabled Safety-Critical Scenario Generation for Autonomous Vehicles](https://arxiv.org/abs/2405.14062)
  - Jiawei Zhang, Chejian Xu, Bo Li **CVPR 2024**
  - Publisher: UIUC, UChicago
  - Task: Scenario Generation
  - Env: [Carla](https://github.com/carla-simulator)
  - Code: [ChatScene](https://github.com/javyduck/ChatScene)
  - Publish Date: 2024.05.22
  - Summary:
    - ChatScene, a novel LLM-based agent capable of generating safety-critical scenarios by first providing textual descriptions and then carefully transforming them into executable simulations in CARLA via Scenic programming language.
    - An expansive retrieval database of Scenic code snippets has been developed. It catalogs diverse adversarial behaviors and traffic configurations, utilizing the rich knowledge stored in LLMs, which significantly augments the variety and critical nature of the driving scenarios generated.

- [Probing Multimodal LLMs as World Models for Driving](https://arxiv.org/abs/2405.05956)
  - Shiva Sreeram, Tsun-Hsuan Wang, Alaa Maalouf, Guy Rosman, Sertac Karaman, Daniela Rus
  - Publisher: MIT CSAIL, TRI, MIT LID
  - Task: Benchmark & Evaluation
  - Code: [DriveSim](https://github.com/sreeramsa/DriveSim)
  - Publish Date: 2024.05.09
  - Summary:
    - A comprehensive experimental study to evaluate the capability of different MLLMs to reason/understand scenarios involving closed-loop driving and making decisions.
    - DriveSim, a specialized simulator designed to generate a diverse array of driving scenarios, thereby providing a platform to test and evaluate/benchmark the capabilities of MLLMs in understanding and reasoning about real-world driving scenes from a fixed in-car camera perspective, the same as the drive viewpoint.

- [OmniDrive: A Holistic LLM-Agent Framework for Autonomous Driving with 3D Perception Reasoning and Planning](https://arxiv.org/abs/2405.01533)
  - Shihao Wang, Zhiding Yu, Xiaohui Jiang, Shiyi Lan, Min Shi, Nadine Chang, Jan Kautz, Ying Li, Jose M. Alvarez
  - Publisher: Beijing Inst of Tech, NVIDIA, Huazhong Univ of Sci and Tech
  - Task: Benchmark & Planning
  - Publisher Data: 2024.05.02
  - Code: [OmniDrive](https://github.com/NVlabs/OmniDrive)
  - Summary:
    - OmniDrive, a holistic framework for strong alignment between agent models and 3D driving tasks.
    - Propose a new benchmark with comprehensive visual question-answering (VQA) tasks, including scene description, traffic regulation, 3D grounding, counterfactual reasoning, decision making and planning.
  
- [Chat2Scenario: Scenario Extraction From Dataset Through Utilization of Large Language Model](https://arxiv.org/abs/2404.16147)
  - Yongqi Zhao, Wenbo Xiao, Tomislav Mihalj, Jia Hu, Arno Eichberger **IEEE IV 2024**
  - Publisher:
  - Publisher Data: 2024.04.26
  - Task: Generation
  - Dataset: [Chat2Scenario](https://github.com/ftgTUGraz/Chat2Scenario)
  - Summary:
    - Chat2Scenario is a web-based tool that allows users to search for specific driving scenarios within a dataset by inputting descriptive functional scenario text.

- [VLAAD: Vision and Language Assistant for Autonomous Driving](https://ieeexplore.ieee.org/document/10495690)
  - SungYeon Park, MinJae Lee, JiHyuk Kang, Hahyeon Choi, Yoonah Park, Juhwan Cho, Adam Lee, DongKyu Kim **WACV 2024 WorkShop**
  - Publisher: Seoul National University, University of California, Berkeley
  - Publisher Data: 2024.04.16
  - Task: VQA
  - Code: [VLAAD](https://github.com/sungyeonparkk/vision-assistant-for-driving)
  - Summary:
    - Introduce a multi-modal instruction tuning dataset that facilitates language models in learning visual instructions across diverse driving scenarios.
    - Capitalizing on this dataset, present a multi-modal LLM driving assistant named VLAAD.


- [REvolve: Reward Evolution with Large Language Models for Autonomous Driving](https://arxiv.org/abs/2406.01309)
  - Rishi Hazra, Alkis Sygkounas, Andreas Persson, Amy Loutfi, Pedro Zuidberg Dos Martires
  - Publisher: Centre for Applied Autonomous Sensor Systems (AASS), Örebro University, Swede
  - Task: Reward Generation
  - Env: [AirSim](https://github.com/microsoft/AirSim?tab=readme-ov-file)
  - Project Page: [REvolve](https://rishihazra.github.io/REvolve/)
  - Publish Date: 2024.04.09
  - Summary:
    - Reward Evolve (REvolve), a novel evolutionary framework using LLMs, specifically GPT-4, to output reward functions (as executable Python codes) for AD and evolve them based on human feedback.

- [AGENTSCODRIVER: Large Language Model Empowered Collaborative Driving with Lifelong Learning](https://arxiv.org/pdf/2404.06345.pdf)
  - Senkang Hu, Zhengru Fang, Zihan Fang, Xianhao Chen, Yuguang Fang
  - Publisher: City University of Hong Kong, The University of Hong Kong
  - Task: Planning(Multiple vehicles collaborative)
  - Publish Date: 2024.04.09
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Summary:
    - AGENTSCODRIVER, an LLM-powered multi-vehicle collaborative driving framework with lifelong learning, which allows different driving agents to communicate with each other and collaboratively drive in complex traffic scenarios.
    - It features reasoning engine, cognitive memory, reinforcement reflection, and communication module. 

- [Multi-Frame, Lightweight & Efficient Vision-Language Models for Question Answering in Autonomous Driving](https://arxiv.org/abs/2403.19838)
  - Akshay Gopalkrishnan, Ross Greer, Mohan Trivedi
  - Publisher: UCSD
  - Task: QA
  - Publish Date: 2024.03.28
  - Code: [official](https://github.com/akshaygopalkr/EM-VLM4AD)
  - Datasets: [DriveLM](https://github.com/OpenDriveLab/DriveLM)
  - Summary:
    - EM-VLM4AD, an efficient, lightweight, multi-frame vision language model which performs Visual Question Answering for autonomous driving.
    - EM-VLM4AD requires at least 10 times less memory and floating point operations, while also achieving higher BLEU-4, METEOR, CIDEr, and ROGUE scores than the existing baseline on the DriveLM dataset.

- [LC-LLM: Explainable Lane-Change Intention and Trajectory Predictions with Large Language Models](https://arxiv.org/abs/2403.18344)
  - Mingxing Peng, Xusen Guo, Xianda Chen, Meixin Zhu, Kehua Chen, Hao (Frank) Yang, Xuesong Wang, Yinhai Wang
  - Publisher: The Hong Kong University of Science and Technology, Johns Hopkins University, Tongji University, STAR Lab
  - Task: Trajectory Prediction
  - Publish Date: 2024.03.27
  - Datasets: [highD](https://levelxdata.com/highd-dataset/)
  - Summary:
    - LC-LLM, the first Large Language Model for lane change prediction. It leverages the powerful capabilities of LLMs to understand complex interactive scenarios, enhancing the performance of lane change prediction.
    - LC-LLM achieves explainable predictions. It not only predicts lane change intentions and trajectories but also generates explanations for the prediction results.

- [AIDE: An Automatic Data Engine for Object Detection in Autonomous Driving](https://arxiv.org/abs/2403.17373)
  - Mingfu Liang, Jong-Chyi Su, Samuel Schulter, Sparsh Garg, Shiyu Zhao, Ying Wu, Manmohan Chandraker
  - Publisher: Northwestern University, NEC Laboratories America, Rutgers University, UC San Diego
  - Publish Date: 2024.03.26
  - Task: Object Detection
  - Datasets: [Mapillary](https://www.mapillary.com/dataset/vistas), [Cityscapes](https://www.cityscapes-dataset.com/), [nuImages](https://www.nuscenes.org/nuimages), [BDD100k](https://www.vis.xyz/bdd100k/), [Waymo](https://waymo.com/open/), [KITTI](https://www.cvlibs.net/datasets/kitti/)
  - Summary:
    - An Automatic Data Engine (AIDE) that can automatically identify the issues, efficiently curate data, improve the model using auto-labeling, and verify the model through generated diverse scenarios.

- [Engineering Safety Requirements for Autonomous Driving with Large Language Models](https://arxiv.org/abs/2403.16289)
  - Ali Nouri, Beatriz Cabrero-Daniel, Fredrik Törner, Hȧkan Sivencrona, Christian Berger
  - Publisher: Chalmers University of Technology, University of Gothenburg, Volvo Cars, Zenseact, University of Gothenburg
  - Task: QA
  - Publish Date: 2024.03.24
  - Summary:
    - Propose a prototype of a pipeline of prompts and LLMs that receives an item definition and outputs solutions in the form of safety requirements.

- [LeGo-Drive: Language-enhanced Goal-oriented Closed-Loop End-to-End Autonomous Driving](https://arxiv.org/abs/2403.20116)
  - Pranjal Paul, Anant Garg, Tushar Choudhary, Arun Kumar Singh, K. Madhava Krishna
  - Publisher: The International Institute of Information Technology, Hyderabad, University of Tartu, Estonia
  - Project Page: [LeGo-Drive](https://reachpranjal.github.io/lego-drive/)
  - Code: [LeGo-Drive](https://github.com/reachpranjal/lego-drive)
  - Env: [Carla](https://github.com/carla-simulator)
  - Task: Trajectory Prediction
  - Publish Date: 2024.03.20
  - Summary:
    - A novel planning-guided end-to-end LLM-based goal point navigation solution that predicts and improves the desired state by dynamically interacting with the
environment and generating a collision-free trajectory.

- [Hybrid Reasoning Based on Large Language Models for Autonomous Car Driving](https://arxiv.org/abs/2402.13602v3)
  - Mehdi Azarafza, Mojtaba Nayyeri, Charles Steinmetz, Steffen Staab, Achim Rettberg
  - Publisher: Univ. of Applied Science Hamm-Lippstadt, University of Stuttgart
  - Publish Date: 2024.03.18
  - Task: Reasoning
  - Env: [Carla](https://github.com/carla-simulator)
  - Summary:
    - Combining arithmetic and commonsense elements, utilize the objects detected by YOLOv8.
    - Regarding the "location of the object," "speed of our car," "distance to the object," and "our car’s direction" are fed into the large language model for mathematical calculations within CARLA.
    - After formulating these calculations based on overcoming weather conditions, precise control values for brake and speed are generated.

- [Large Language Models Powered Context-aware Motion Prediction](https://arxiv.org/pdf/2403.11057.pdf)
  - Xiaoji Zheng, Lixiu Wu, Zhijie Yan, Yuanrong Tang, Hao Zhao, Chen Zhong, Bokui Chen, Jiangtao Gong
  - Publisher: Tsinghua University
  - Task: Motion Prediction
  - Publish Data: 2024.03.17
  - Dataset: [WOMD](https://github.com/waymo-research/waymo-open-dataset)
  - Summary:
    - Design and conduct prompt engineering to enable an unfine-tuned GPT4-V to comprehend complex traffic scenarios.
    - Introduced a novel approach that combines the context information outputted by GPT4-V with [MTR](https://arxiv.org/abs/2209.13508).

- [Generalized Predictive Model for Autonomous Driving](https://arxiv.org/abs/2403.09630)
  - Jiazhi Yang, Shenyuan Gao, Yihang Qiu, Li Chen, Tianyu Li, Bo Dai, Kashyap Chitta, Penghao Wu, Jia Zeng, Ping Luo, Jun Zhang, Andreas Geiger, Yu Qiao, Hongyang Li **ECCV 2024**
  - Publisher:  OpenDriveLab and Shanghai AI Lab, Hong Kong University of Science and Technology, University of Hong Kong, University of Tubingen, Tubingen AI Center
  - Task: Datasets + Generation
  - Code: [DriveAGI](https://github.com/OpenDriveLab/DriveAGI.)
  - Publish Date: 2024.03.14
  - Summary:
    - Introduce the first large-scale video prediction model in the autonomous driving discipline.
    - The resultant dataset accumulates over 2000 hours of driving videos, spanning areas all over the world with diverse weather conditions and traffic scenarios.
    - GenAD, inheriting the merits from recent latent diffusion models, handles the challenging dynamics in driving scenes with novel temporal reasoning blocks.

- [LLM-Assisted Light: Leveraging Large Language Model Capabilities for Human-Mimetic Traffic Signal Control in Complex Urban Environments](https://arxiv.org/abs/2403.08337)
  - Maonan Wang, Aoyu Pang, Yuheng Kan, Man-On Pun, Chung Shue Chen, Bo Huang
  - Publisher: The Chinese University of Hong Kong, Shanghai AI Laboratory, SenseTime Group Limited, Nokia Bell Labs
  - Publish Date: 2024.03.13
  - Task: Generation
  - Code: [LLM-Assisted-Light](https://github.com/Traffic-Alpha/LLM-Assisted-Light)
  - Summary:
    - LA-Light, a hybrid TSC framework that integrates the human-mimetic reasoning capabilities of LLMs, enabling the signal control algorithm to interpret and respond to complex traffic scenarios with the nuanced judgment typical of human cognition.
    - A closed-loop traffic signal control system has been developed, integrating LLMs with a comprehensive suite of interoperable tools.

- [DriveDreamer-2: LLM-Enhanced World Models for Diverse Driving Video Generation](https://arxiv.org/abs/2403.06845)
  - Guosheng Zhao, Xiaofeng Wang, Zheng Zhu, Xinze Chen, Guan Huang, Xiaoyi Bao, Xingang Wang
  - Publisher: Institute of Automation, Chinese Academy of Sciences, GigaAI
  - Publish Date: 2024.03.11
  - Task: Generation
  - Project: [DriveDreamer-2](https://drivedreamer2.github.io)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - DriveDreamer-2, which builds upon the framework of [DriveDreamer](#DriveDreamer) and incorporates a Large Language Model (LLM) to generate user-defined driving videos.
    - UniMVM(Unified Multi-View Model) enhances temporal and spatial coherence in the generated driving videos.
    - HDMap generator ensure the background elements do not conflict with the foreground trajectories.
    - Utilize the constructed text-to-script dataset to finetune GPT-3.5 into an LLM with specialized trajectory generation knowledge.

- [Editable Scene Simulation for Autonomous Driving via Collaborative LLM-Agents](https://arxiv.org/abs/2402.05746)
  - Yuxi Wei, Zi Wang, Yifan Lu, Chenxin Xu, Changxing Liu, Hao Zhao, Siheng Chen, Yanfeng Wang
  - Publisher: Shanghai Jiao Tong University, Shanghai AI Laboratory, Carnegie Mellon University, Tsinghua University
  - Publish Date: 2024.03.11
  - Task: Generation
  - Code: [ChatSim](https://github.com/yifanlu0227/ChatSim)
  - Datasets: [Waymo](https://waymo.com/open/)
  - Summary:
    - ChatSim, the first system that enables editable photo-realistic 3D driving scene simulations via natural language commands with external digital assets.
    - McNeRF, a novel neural radiance field method that incorporates multi-camera inputs, offering a broader scene rendering. It helps generate photo-realistic outcomes.
    - McLight, a novel multicamera lighting estimation that blends skydome and surrounding lighting. It makes external digital assets with their realistic textures and materials.
  
- [Embodied Understanding of Driving Scenarios](https://arxiv.org/abs/2403.04593)
  - Yunsong Zhou, Linyan Huang, Qingwen Bu, Jia Zeng, Tianyu Li, Hang Qiu, Hongzi Zhu, Minyi Guo, Yu Qiao, Hongyang Li **ECCV 2024**
  - Shanghai AI Lab, Shanghai Jiao Tong University, University of California, Riverside
  - Publish Date: 2024.03.07
  - Task: Benchmark & Scene Understanding
  - Code: [ELM](https://github.com/OpenDriveLab/ELM)
  - Summary:
    - ELM is an embodied language model for understanding the long-horizon driving scenarios in space and time. 

- [DriveVLM: The Convergence of Autonomous Driving and Large Vision-Language Models](https://arxiv.org/abs/2402.12289) 
  - Xiaoyu Tian, Junru Gu, Bailin Li, Yicheng Liu, Chenxu Hu, Yang Wang, Kun Zhan, Peng Jia, Xianpeng Lang, Hang Zhao
  - Publisher: IIIS, Tsinghua University, Li Auto
  - Publish Date: 2024.02.25
  - Task: + Planning
  - Project: [DriveVLM](https://tsinghua-mars-lab.github.io/DriveVLM/)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes), SUP-AD
  - Summary:
    - DriveVLM, a novel autonomous driving system that leverages VLMs for effective scene understanding and planning.
    - DriveVLM-Dual, a hybrid system that incorporates DriveVLM and a traditional autonomous pipeline. 

- [GenAD: Generative End-to-End Autonomous Driving](https://arxiv.org/abs/2402.11502)
  - Wenzhao Zheng, Ruiqi Song, Xianda Guo, Long Chen  **ECCV 2024**
  - University of California, Berkeley, Waytous, Institute of Automation, Chinese Academy of Sciences
  - Publish Date: 2024.02.20
  - Task: Generation
  - Code: [GenAD](https://github.com/wzzheng/GenAD)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - GenAD models autonomous driving as a trajectory generation problem to unleash the full potential of endto-end methods. 
    - Propose an instance-centric scene tokenizer that first transforms the surrounding scenes into map-aware instance tokens.
    - Employ a variational autoencoder to learn the future trajectory distribution in a structural latent space for trajectory prior modeling and adopt a temporal model to capture the agent and ego movements in the latent space to generate more effective future trajectories. 

- [RAG-Driver: Generalisable Driving Explanations with Retrieval-Augmented In-Context Learning in Multi-Modal Large Language Model](https://arxiv.org/abs/2402.10828)
  - Jianhao Yuan, Shuyang Sun, Daniel Omeiza, Bo Zhao, Paul Newman, Lars Kunze, Matthew Gadd
  - Publisher: University of Oxford, Beijing Academy of Artificial Intelligence
  - Publish Date: 2024.02.16
  - Task: Explainable Driving
  - Project: [RAG-Driver](https://yuanjianhao508.github.io/RAG-Driver/)
  - Summary:
    - RAG-Driver is a Multi-Modal Large Language Model with Retrieval-augmented In-context Learning capacity designed for generalisable and explainable end-to-end driving with strong zero-shot generalisation capacity.
    - Achieve State-of-the-art action explanation and justification performance in both BDD-X (in-distribution) and SAX (out-distribution) benchmarks. 

- [Driving Everywhere with Large Language Model Policy Adaptation](https://arxiv.org/abs/2402.05932)
  - Boyi Li, Yue Wang, Jiageng Mao, Boris Ivanovic, Sushant Veer, Karen Leung, Marco Pavone **CVPR 2024**
  - Publisher: NVIDIA, University of Southern California, University of Washington, Stanford University
  - Publish Date: 2024.02.08
  - Task: Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Project: [LLaDA](https://boyiliee.github.io/llada/)
  - Summary:
    - LLaDA is a training-free mechanism to assist human drivers and adapt autonomous driving policies to new environments.
    - Traffic Rule Extractor (TRE), which aims to organize and filter the inputs (initial plan+unique traffic code) and feed the output into the frozen LLMs to obtain the final new plan. 
    - LLaDA set GPT-4 as default LLM.

- [LimSim++](https://arxiv.org/abs/2402.01246)
  - Daocheng Fu, Wenjie Lei, Licheng Wen, Pinlong Cai, Song Mao, Min Dou, Botian Shi, Yu Qiao
  - Publisher: Shanghai Artificial Intelligence Laboratory, Zhejiang University
  - Publish Date: 2024.02.02
  - Project: [LimSim++](https://pjlab-adg.github.io/limsim_plus/)
  - Summary:
    - LimSim++, an extended version of LimSim designed for the application of (M)LLMs in autonomous driving.
    - Introduce a baseline (M)LLM-driven framework, systematically validated through quantitative experiments across diverse scenarios.

- [LangProp: A code optimization framework using Language Models applied to driving](https://openreview.net/forum?id=UgTrngiN16)
  - Shu Ishida, Gianluca Corrado, George Fedoseev, Hudson Yeo, Lloyd Russell, Jamie Shotton, João F. Henriques, Anthony Hu
  - Publisher: Wayve Technologies, Visual Geometry Group, University of Oxford
  - Publish Date: 2024.01.18
  - Task: Code generation, Planning
  - Code: [LangProp](https://github.com/shuishida/LangProp)
  - Env: [CARLA](https://github.com/carla-simulator)
  - Summary:
    - LangProp is a framework for iteratively optimizing code generated by large language models (LLMs) in a supervised/reinforcement learning setting.
    - Use LangProp in CARLA and generate driving code based on the state of the scene.

- [VLP: Vision Language Planning for Autonomous Driving](https://arxiv.org/abs/2401.05577)
  - Chenbin Pan, Burhaneddin Yaman, Tommaso Nesti, Abhirup Mallik, Alessandro G Allievi, Senem Velipasalar, Liu Ren **CVPR 2024**
  - Publisher: Syracuse University, Bosch Research North America & Bosch Center for Artificial Intelligence (BCAI)
  - Publish Date: 2024.01.14
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - Propose VLP, a Vision Language Planning model, which is composed of novel components ALP and SLP, aiming to improve the ADS from self-driving BEV reasoning and self-driving decision-making aspects, respectively.
    - ALP(agent-wise learning paradigm) aligns the produced BEV with a true bird’s-eye-view map.
    - SLP(selfdriving-car-centric learning paradigm) aligns the ego-vehicle query feature with the ego-vehicle textual planning feature.

- [DME-Driver: Integrating Human Decision Logic and 3D Scene Perception in Autonomous Driving](https://arxiv.org/abs/2401.03641)
  - Wencheng Han, Dongqian Guo, Cheng-Zhong Xu, and Jianbing Shen
  - Publisher: SKL-IOTSC, CIS, University of Macau
  - Publish Date: 2024.01.08
  - Summary:
    - DME-Driver = Decision-Maker + Executor + CL
    - Executor network which is based on UniAD incorporates textual information for the OccFormer and the Planning module.
    - Decision-Maker which is based on LLaVA process inputs from three different modalities: visual inputs from the current and previous scenes textual inputs in the form of prompts, and current status information detailing the vehicle’s operating state.
    - CL is a consistency loss mechanism, slightly reducing performance metrics but significantly enhancing decision alignment between Executor and Decision-Maker.

- [AccidentGPT: Accident Analysis and Prevention from V2X Environmental Perception with Multi-modal Large Model](https://arxiv.org/abs/2312.13156)
  - Lening Wang, Yilong Ren, Han Jiang, Pinlong Cai, Daocheng Fu, Tianqi Wang, Zhiyong Cui, Haiyang Yu, Xuesong Wang, Hanchu Zhou, Helai Huang, Yinhai Wang
  - Publisher: Beihang University, Shanghai Artificial Intelligence Laboratory, The University of Hong Kong, Zhongguancun Laboratory, Tongji University, Central South University, University of Washington, Seattle
  - Publish Date: 2023.12.29
  - Project page: [AccidentGPT](https://accidentgpt.github.io)
  - Summary:
    - AccidentGPT, a comprehensive accident analysis and prevention multi-modal large model.
    - Integrates multi-vehicle collaborative perception for enhanced environmental understanding and collision avoidance.
    - Offer advanced safety features such as proactive remote safety warnings and blind spot alerts.
    - Serve traffic police and management agencies by providing real-time intelligent analysis of traffic safety factors.

- [Holistic Autonomous Driving Understanding by Bird’s-Eye-View Injected Multi-Modal Large Models](https://arxiv.org/abs/2401.00988)
  - Xinpeng Ding, Jinahua Han, Hang Xu, Xiaodan Liang, Wei Zhang, Xiaomeng Li **CVPR 2024**
  - Publisher: Hong Kong University of Science and Technology, Huawei Noah’s Ark Lab, Sun Yat-Sen University
  - Publish Date: 2023.12.21
  - Task: Datasets + VQA
  - Code: [official](https://github.com/xmed-lab/NuInstruct)
  - Summary:
    - Introduce NuInstruct, a novel dataset with 91K multi-view video-QA pairs across 17 subtasks, which based on [nuScenes](https://www.nuscenes.org/nuscenes).
    - Propose BEV-InMLMM to integrate instructionaware BEV features with existing MLLMs, enhancing them with a full suite of information, including temporal, multi-view, and spatial details.

- [LLM-ASSIST: Enhancing Closed-Loop Planning with Language-Based Reasoning](https://arxiv.org/abs/2401.00125)
  - S P Sharan, Francesco Pittaluga, Vijay Kumar B G, Manmohan Chandraker
  - Publisher: UT Austin， NEC Labs America， UC San Diego
  - Publish Date: 2023.12.30
  - Task: Planning
  - Env/Datasets: nuPlan Closed-Loop Non-Reactive Challenge
  - Project: [LLM-ASSIST](https://llmassist.github.io/)
  - Summary:
    - LLM-Planner takes over scenarios that PDM-Closed cannot handle
    - Propose two LLM-based planners.
      - LLM-ASSIST(unc) considers the most unconstrained version of the planning problem, in which the LLM must directly return a safe future trajectory for the ego car. 
      - LLM-ASSIST(par) considers a parameterized version of the planning problem, in which the LLM must only return a set of parameters for a rule-based planner, PDM-Closed.

- [DriveLM: Driving with Graph Visual Question Answering](https://arxiv.org/pdf/2312.14150.pdf)
  - Chonghao Sima, Katrin Renz, Kashyap Chitta, Li Chen, Hanxue Zhang, Chengen Xie, Ping Luo, Andreas Geiger, Hongyang Li **ECCV 2024**
  - Publisher: OpenDriveLab, University of Tübingen, Tübingen AI Center, University of Hong Kong
  - Code: [official](https://github.com/OpenDriveLab/DriveLM)
  - Publish Date: 2023.12.21
  - Summary:
    - DriveLM-Task
      - Graph VQA involves formulating P1-3(Perception, Prediction, Planning) reasoning as a series of questionanswer pairs (QAs) in a directed graph.
    - DriveLM-Data
      - DriveLM-Carla
        - Collect data using CARLA 0.9.14 in the Leaderboard 2.0 framework [17] with a privileged rule-based expert.
      - Drive-nuScenes
        - Selecting key frames from video clips, choosing key objects within these key frames, and subsequently annotating the frame-level P1−3 QAs for these key objects. A portion of the Perception QAs are generated from the nuScenes and [OpenLane-V2](https://github.com/OpenDriveLab/OpenLane-V2) ground truth, while the remaining QAs are manually annotated.
    - DriveLM-Agent
      - DriveLMAgent is built upon a general vision-language model and can therefore exploit underlying knowledge gained during pre-training. 

- [LingoQA: Video Question Answering for Autonomous Driving](https://arxiv.org/abs/2312.14115)
  - Ana-Maria Marcu, Long Chen, Jan Hünermann, Alice Karnsund, Benoit Hanotte, Prajwal Chidananda, Saurabh Nair, Vijay Badrinarayanan, Alex Kendall, Jamie Shotton, Oleg Sinavski
  - Publisher: Wayve
  - Task: VQA + Evaluation/Datasets
  - Code: [official](https://github.com/wayveai/LingoQA)
  - Publish Date: 2023.12.21
  - Summary:
    - Introduce a novel benchmark for autonomous driving video QA using a learned text classifier for evaluation. 
    - Introduce a Video QA dataset of central London consisting of 419k samples with its free-form questions and answers.
    - Establish a new baseline based on Vicuna-1.5-7B for this field with an identified model combination.

- [DriveMLM: Aligning Multi-Modal Large Language Models with Behavioral Planning States for Autonomous Driving](https://arxiv.org/abs/2312.09245)
  - Wenhai Wang, Jiangwei Xie, ChuanYang Hu, Haoming Zou, Jianan Fan, Wenwen Tong, Yang Wen, Silei Wu, Hanming Deng, Zhiqi Li, Hao Tian, Lewei Lu, Xizhou Zhu, Xiaogang Wang, Yu Qiao, Jifeng Dai
  - Publisher: OpenGVLab, Shanghai AI Laboratory, The Chinese University of Hong Kong, SenseTime Research, Stanford University, Nanjing University, Tsinghua University
  - Task: Planning + Explanation
  - Code: [official](https://github.com/OpenGVLab/DriveMLM)
  - Env: [Carla](https://carla.org/)
  - Publish Date: 2023.12.14
  - Summary:
    - DriveMLM, the first LLM-based AD framework that can perform close-loop
autonomous driving in realistic simulators.
    - Design an MLLM planner for decision prediction, and develop a data engine that can effectively generate decision states and corresponding explanation annotation for model training and evaluation.
    - Achieve 76.1 DS, 0.955 MPI results on CARLA Town05 Long.

- [Large Language Models for Autonomous Driving: Real-World Experiments](https://arxiv.org/abs/2312.09397)
  - Can Cui, Yunsheng Ma, Xu Cao, Wenqian Ye, Yang Zhou, Kaizhao Liang, Jintai Chen, Juanwu Lu, Zichong Yang, Kuei-Da Liao, Tianren Gao, Erlong Li, Kun Tang, Zhipeng Cao, Tong Zhou, Ao Liu, Xinrui Yan, Shuqi Mei, Jianguo Cao, Ziran Wang, Chao Zheng
  - Publisher: Purdue University
  - Publish Date: 2023.12.14
  - Project: [official](https://www.youtube.com/playlist?list=PLgcRcf9w8BmJfZigDhk1SAfXV0FY65cO7)
  - Summary:
    - Introduce a Large Language Model (LLM)-based framework Talk-to-Drive (Talk2Drive) to process verbal commands from humans and make autonomous driving decisions with contextual information, satisfying their personalized preferences for safety, efficiency, and comfort.

- [LMDrive: Closed-Loop End-to-End Driving with Large Language Models](https://arxiv.org/abs/2312.07488)
  - Hao Shao, Yuxuan Hu, Letian Wang, Steven L. Waslander, Yu Liu, Hongsheng Li      **CVPR 2024**
  - Publisher: CUHK MMLab, SenseTime Research, CPII under InnoHK, University of Toronto, Shanghai Artificial Intelligence Laboratory
  - Task: Planning + Datasets
  - Code: [official](https://github.com/opendilab/LMDrive)
  - Env: [Carla](https://carla.org/)
  - Publish Date: 2023.12.12
  - Summary:
    - LMDrive, a novel end-to-end, closed-loop, languagebased autonomous driving framework.
    - Release 64K clips dataset, including navigation instruction, notice instructions, multi-modal multi-view sensor data, and control signals.
    - Present the benchmark LangAuto for evaluating the autonomous agents.

- [Evaluation of Large Language Models for Decision Making in Autonomous Driving](https://arxiv.org/pdf/2312.06351.pdf)
  - Kotaro Tanahashi, Yuichi Inoue, Yu Yamaguchi, Hidetatsu Yaginuma, Daiki Shiotsuka, Hiroyuki Shimatani, Kohei Iwamasa, Yoshiaki Inoue, Takafumi Yamaguchi, Koki Igari, Tsukasa Horinouchi, Kento Tokuhiro, Yugo Tokuchi, Shunsuke Aoki
  - Publisher: Turing Inc., Japan
  - Task: Evalution
  - Publish Date: 2023.12.11
  - Summary:
    - Evaluate the two core capabilities
      - the spatial awareness decision-making ability, that is, LLMs can accurately identify the spatial layout based on coordinate information;
      - the ability to follow traffic rules to ensure that LLMs Ability to strictly abide by traffic laws while driving

- [LaMPilot: An Open Benchmark Dataset for Autonomous Driving with Language Model Programs](https://arxiv.org/abs/2312.04372)
  - Yunsheng Ma, Can Cui, Xu Cao, Wenqian Ye, Peiran Liu, Juanwu Lu, Amr Abdelraouf, Rohit Gupta, Kyungtae Han, Aniket Bera, James M. Rehg, Ziran Wang
  - Publisher: Purdue University, University of Illinois Urbana-Champaign, University of Virginia, InfoTech Labs, Toyota Motor North American
  - Task: Benchmark
  - Publish Date: 2023.12.07
  - Summary:
    - LaMPilot is the first interactive environment and dataset designed for evaluating LLM-based agents in a driving context.
    - It contains 4.9K scenes and is specifically designed to evaluate command tracking tasks in autonomous driving.

- [Reason2Drive: Towards Interpretable and Chain-based Reasoning for Autonomous Driving](https://arxiv.org/abs/2312.03661)
  - Ming Nie, Renyuan Peng, Chunwei Wang, Xinyue Cai, Jianhua Han, Hang Xu, Li Zhang
  - Publisher: Fudan University, Huawei Noah’s Ark Lab
  - Task: VQA + Datasets
  - Code: [official](https://github.com/fudan-zvg/Reason2Drive)
  - Datasets:
    - [nuScenes](https://www.nuscenes.org/nuscenes)
    - [Waymo](https://waymo.com/open/)
    - [ONCE](https://once-for-auto-driving.github.io/index.html)
  - Publish Date: 2023.12.06
  - Summary:
    - Reason2Drive, a benchmark dataset with over 600K video-text pairs, aimed at facilitating the study of interpretable reasoning in complex driving.
    - Introduce a novel evaluation metric to assess chain-based reasoning performance in autonomous driving environments, and address the semantic ambiguities of existing metrics such as BLEU and CIDEr.
    - Introduce a straightforward yet effective framework that enhances existing VLMs with two new components: a prior tokenizer and an instructed vision decoder.

- [GPT-4 Enhanced Multimodal Grounding for Autonomous Driving: Leveraging Cross-Modal Attention with Large Language Models](https://arxiv.org/abs/2312.03543)
  - Haicheng Liao, Huanming Shen, Zhenning Li, Chengyue Wang, Guofa Li, Yiming Bie, Chengzhong Xu
  - Publisher: University of Macau, UESTC, Chongqing University, Jilin University
  - Task: Detection/Prediction
  - Code: [official](https://github.com/Petrichor625/Talk2car_CAVG)
  - Datasets:
    - [Talk2car](https://github.com/talk2car/Talk2Car)
  - Publish Date: 2023.12.06
  - Summaray:
    - Utilize five encoder Text, Image, Context, and Cross-Modal—with a Multimodal decoder to pridiction object bounding box.

- [Dolphins: Multimodal Language Model for Driving](https://arxiv.org/abs/2312.00438)
  - Yingzi Ma, Yulong Cao, Jiachen Sun, Marco Pavone, Chaowei Xiao **ECCV 2024**
  - Publisher: University of Wisconsin-Madison, NVIDIA, University of Michigan, Stanford University
  - Task: VQA
  - Project: [Dolphins](https://vlm-driver.github.io/)
  - Code: [Dolphins](https://github.com/vlm-driver/Dolphins)
  - Datasets: 
    - Image instruction-following dataset
      - [GQA](https://cs.stanford.edu/people/dorarad/gqa/about.html)
      - [MSCOCO](https://cocodataset.org/#home): [VQAv2](https://visualqa.org/), [OK-VQA](https://okvqa.allenai.org/), [TDIUC](https://kushalkafle.com/projects/tdiuc.html), [Visual Genome dataset](https://homes.cs.washington.edu/~ranjay/visualgenome/index.html)
    - Video instruction-following dataset
      - [BDD-X](https://github.com/JinkyuKimUCB/BDD-X-dataset)
  - Publish Date: 2023.12.01
  - Summary:
    - Dolphins which is base on OpenFlamingo architecture is a VLM-based conversational driving assistant.
    - Devise grounded CoT (GCoT) instruction tuning and develop datasets.

- [Driving into the Future: Multiview Visual Forecasting and Planning with World Model for Autonomous Driving](https://arxiv.org/abs/2311.17918)
  - Yuqi Wang, Jiawei He, Lue Fan, Hongxin Li, Yuntao Chen, Zhaoxiang Zhang
  - Publisher: CASIA, CAIR, HKISI, CAS
  - Task: Generation
  - Project: [Drive-WM](https://drive-wm.github.io/)
  - Code: [Drive-WM](https://github.com/BraveGroup/Drive-WM)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes), [Waymo Open Dataset](https://waymo.com/open/)
  - Publish Date: 2023.11.29
  - Summary:
    - Drive-WM, a multiview world model, which is capable of generating high-quality, controllable, and consistent multiview videos in autonomous driving scenes.
    - The first to explore the potential application of the world model in end-to-end planning for autonomous driving.

- [Empowering Autonomous Driving with Large Language Models: A Safety Perspective](https://arxiv.org/abs/2312.00812)
  - Yixuan Wang, Ruochen Jiao, Chengtian Lang, Sinong Simon Zhan, Chao Huang, Zhaoran Wang, Zhuoran Yang, Qi Zhu
  - Publisher: Northwestern University, University of Liverpool, Yale University
  - Task: Planning
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Code: [official](https://github.com/wangyixu14/llm_conditioned_mpc_ad)
  - Publish Date: 2023.11.28
  - Summary:
    - Deploys the LLM as an intelligent decision-maker in planning, incorporating safety verifiers for contextual safety learning to enhance overall AD performance and safety.

- [GPT-4V Takes the Wheel: Evaluating Promise and Challenges for Pedestrian Behavior Prediction](https://arxiv.org/abs/2311.14786)
  - Jia Huang, Peng Jiang, Alvika Gautam, Srikanth Saripalli
  - Publisher: Texas A&M University, College Station, USA
  - Task: Evaluation(Pedestrian Behavior Prediction)
  - Datasets: 
    - [JAAD](https://data.nvision2.eecs.yorku.ca/JAAD_dataset/)
    - [PIE](https://data.nvision2.eecs.yorku.ca/PIE_dataset/)
    - [WiDEVIEW](https://github.com/unmannedlab/UWB_Dataset)
  - Summary:
    - Provides a comprehensive evaluation of the potential of GPT-4V for pedestrian behavior prediction in autonomous driving using publicly available datasets.
    - It still falls short of the state-of-the-art traditional domain-specific models.
    - While GPT-4V represents a considerable advancement in AI capabilities for pedestrian behavior prediction, ongoing development and refinement are necessary to fully harness its capabilities in practical applications.

- [ADriver-I: A General World Model for Autonomous Driving](https://arxiv.org/abs/2311.13549)
  - Fan Jia, Weixin Mao, Yingfei Liu, Yucheng Zhao, Yuqing Wen, Chi Zhang, Xiangyu Zhang, Tiancai Wang
  - Publisher: MEGVII Technology, Waseda University, University of Science and Technology of China, Mach Drive
  - Task: Generation + Planning
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes), Largescale private datasets
  - Publish Date: 2023.11.22
  - Summary:
    - ADriver-I takes the vision-action pairs as inputs and autoregressively predicts the control signal of current frame. The generated control signals together with the historical vision-action pairs are further conditioned to predict the future frames. 
    - MLLM(Multimodal large language model)=[LLaVA-7B-1.5](https://github.com/haotian-liu/LLaVA), VDM(Video Diffusion Model)=[latent-diffusion](https://github.com/CompVis/latent-diffusion)
  - Metrics:
    - L1 error including speed and steer angle of current frame.
    - Quality of Generation: Frechet Inception Distance(FID), Frechet Video Distance(FVD).

- [A Language Agent for Autonomous Driving](https://arxiv.org/abs/2311.10813)
  - Jiageng Mao, Junjie Ye, Yuxi Qian, Marco Pavone, Yue Wang
  - University of Southern California, Stanford University, NVIDIA
  - Task: Generation + Planning
  - Project: [Agent-Driver](https://usc-gvl.github.io/Agent-Driver/)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Publish Date: 2023.11.17
  - Summary:
    - Agent-Driver integrates a tool library for dynamic perception and prediction, a cognitive memory for human knowledge, and a reasoning engine that emulates human decision-making.
    - For motion planning, follow GPT-Driver(#GPT-Driver) and fine-tune the LLM with human driving trajectories in the nuScenes training set for one epoch. 
    - For neural modules, adopte the modules in [UniAD](https://arxiv.org/abs/2212.10156).
  - Metric:
    - L2 error (in meters) and collision rate (in percentage).

- [Human-Centric Autonomous Systems With LLMs for User Command Reasoning](https://arxiv.org/abs/2311.08206)
  - Yi Yang, Qingwen Zhang, Ci Li, Daniel Simões Marta, Nazre Batool, John Folkesson
  - Publisher: KTH Royal Institute of Technology, Scania AB
  - Task: QA
  - Code: [DriveCmd](https://github.com/KTH-RPL/DriveCmd_LLM)
  - Datasets: [UCU Dataset](https://github.com/LLVM-AD/ucu-dataset)
  - Publish Date: 2023.11.14
  - Summary:
    - Propose to leverage the reasoning capabilities of Large Language Models (LLMs) to infer system requirements from in-cabin users’ commands.
    - LLVM-AD Workshop @ WACV 2024 
  - Metric:
    - Accuracy at the question level(accuracy for each individual question).
    - Accuracy at the command level(accuracy is only acknowledged if all questions for a particular command are correctly identified).

- [On the Road with GPT-4V(ision): Early Explorations of Visual-Language Model on Autonomous Driving](https://arxiv.org/abs/2311.05332)
  - Licheng Wen, Xuemeng Yang, Daocheng Fu, Xiaofeng Wang, Pinlong Cai, Xin Li, Tao Ma, Yingxuan Li, Linran Xu, Dengke Shang, Zheng Zhu, Shaoyan Sun, Yeqi Bai, Xinyu Cai, Min Dou, Shuanglu Hu, Botian Shi
  - Publisher: Shanghai Artificial Intelligence Laboratory,  GigaAI, East China Normal University, The Chinese University of Hong Kong, WeRide.ai
  - Project: [official](https://github.com/PJLab-ADG/GPT4V-AD-Exploration)
  - Datasets:
    - Scenario Understanding: [nuScenes](https://www.nuscenes.org/nuscenes), [BDD-X](https://github.com/JinkyuKimUCB/BDD-X-dataset), [Carla](https://github.com/carla-simulator), [TSDD](http://www.nlpr.ia.ac.cn/pal/trafficdata/detection.html), [Waymo](https://arxiv.org/abs/1912.04838), [DAIR-V2X](https://thudair.baai.ac.cn/index), [CitySim](https://github.com/ozheng1993/UCF-SST-CitySim-Dataset).
    - Reasoning Capability: [nuScenes](https://www.nuscenes.org/nuscenes), [D2-city](https://arxiv.org/abs/1904.01975), [Carla](https://github.com/carla-simulator), [CODA](https://arxiv.org/abs/2203.07724) and the internet
    - Act as a driver: Real-world driving scenarios.
  - Publish Date: 2023.11.9 
  - Summary:
    - Conducted a comprehensive and multi-faceted evaluation of the GPT-4V in various autonomous driving scenarios.
    - Test the capabilities of GPT-4V in Scenario Understanding, Reasoning, Act as a driver.

- [ChatGPT as Your Vehicle Co-Pilot: An Initial Attempt](https://ieeexplore.ieee.org/document/10286969)
  - Shiyi Wang, Yuxuan Zhu, Zhiheng Li, Yutong Wang, Li Li, Zhengbing He
  - Publisher: Tsinghua University, Institute of Automation, Chinese Academy of Sciences, Massachusetts Institute of Technology
  - Task: Planning
  - Publish Date: 2023.10.17
  - Summary:
    - Design a universal framework that embeds LLMs as a vehicle "Co-Pilot" of driving, which can accomplish specific driving tasks with human intention satisfied based on the information provided.

- [MagicDrive: Street View Generation with Diverse 3D Geometry Control](https://arxiv.org/abs/2310.02601)
  - Ruiyuan Gao, Kai Chen, Enze Xie, Lanqing Hong, Zhenguo Li, Dit-Yan Yeung, Qiang Xu
  - Publisher: The Chinese University of Hong Kong, Hong Kong University of Science and Technology, Huawei Noah’s Ark Lab
  - Task: Generation
  - Project: [MagicDrive](https://gaoruiyuan.com/magicdrive/)
  - Code: [MagicDrive](https://github.com/cure-lab/MagicDrive)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Publish Date: 2023.10.13
  - Summary:
    - MagicDrive generates highly realistic images, exploiting geometric information from 3D annotations by independently encoding road maps, object boxes, and camera parameters for precise, geometry-guided synthesis. This approach effectively solves the challenge of multi-camera view consistency.
    - It also faces huge challenges in some complex scenes, such as night views and unseen weather conditions.

- [Receive, Reason, and React: Drive as You Say with Large Language Models in Autonomous Vehicles](https://arxiv.org/abs/2310.08034)
  - Can Cui, Yunsheng Ma, Xu Cao, Wenqian Ye, Ziran Wang
  - Publisher: Purdue University,  University of Illinois Urbana-Champaign，University of Virginia，PediaMed.AI.
  - Task: Planning
  - Project: [video](https://www.youtube.com/playlist?list=PLgcRcf9w8BmLJi_fqTGq-7KCZsbpEIE4a)
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Publish Date: 2023.10.12
  - Summary:
    - Utilize LLMs’ linguistic and contextual understanding abilities with specialized tools to integrate the language and reasoning capabilities of LLMs into autonomous vehicles.

- [DrivingDiffusion: Layout-Guided multi-view driving scene video generation with latent diffusion model](https://arxiv.org/abs/2310.07771)
  - Xiaofan Li, Yifu Zhang, Xiaoqing Ye
  - Publisher: Baidu Inc.
  - Task: Generation
  - Project: [official](https://drivingdiffusion.github.io/)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Summary:
    - Address the new problem of multi-view video data generation from 3D layout in complex urban scenes.'
    - Propose a generative model DrivingDiffusion to ensure the cross-view, cross-frame consistency and the instance quality of the generated videos.
    - Achieve state-of-the-art video synthesis performance on nuScenes dataset.
  - Metrics:
    - Quality of Generation: Frechet Inception Distance(FID), Frechet Video Distance(FVD)
    - Segmentation Metrics: mIoU

- <a id="LanguageMPC"></a>[LanguageMPC: Large Language Models as Decision Makers for Autonomous Driving](https://arxiv.org/pdf/2310.03026)
  - Hao Sha, Yao Mu, Yuxuan Jiang, Li Chen, Chenfeng Xu, Ping Luo, Shengbo Eben Li, Masayoshi Tomizuka, Wei Zhan, Mingyu Ding
  - Publisher: Tsinghua University, The University of Hong Kong, University of California, Berkeley
  - Task: Planning/Control
  - Code: [official](https://sites.google.com/view/llm-mpc)
  - Env: 
    - [ComplexUrbanScenarios](https://github.com/liuyuqi123/ComplexUrbanScenarios)
    - [Carla](https://github.com/carla-simulator)
  - Publish Date: 2023.10.04
  - Summary:
    - Leverage LLMs to provide high-level decisions through chain-of-thought.
    - Convert high-level decisions into mathematical representations to guide the bottom-level controller(MPC).
    - Metrics: Number of failure/collision cases， Inefficiency，time, Penalty

- <a id="DrivingwithLLMs"></a>[Driving with LLMs: Fusing Object-Level Vector Modality for Explainable Autonomous Driving](https://browse.arxiv.org/abs/2310.01957)
  - Long Chen, Oleg Sinavski, Jan Hünermann, Alice Karnsund, Andrew James Willmott, Danny Birch, Daniel Maund, Jamie Shotton
  - Publisher: Wayve
  - Task: Planning + VQA
  - Code: [official](https://github.com/wayveai/Driving-with-LLMs)
  - Simulator: a custom-built realistic 2D simulator.(The simulator is not open source.)
  - Datasets: [Driving QA](https://github.com/wayveai/Driving-with-LLMs/tree/main/data), data collection using RL experts in simulator.
  - Publish Date: 2023.10.03
  - Summary:
    - Propose a unique object-level multimodal LLM architecture(Llama2+Lora), using only vectorized representations as input.
    - Develop a new dataset of 160k QA pairs derived from 10k driving scenarios(control commands collected by RL(PPO), QA pair generated by GPT-3.5)
    - Metrics: 
      - Accuracy of traffic light detection
      - MAE for traffic light distance prediction
      - MAE for acceleration
      - MAE for brake pressure
      - MAE for steering wheel angle

- [Talk2BEV: Language-enhanced Bird’s-eye View Maps for Autonomous Driving](https://arxiv.org/abs/2310.02251)
  - Vikrant Dewangan, Tushar Choudhary, Shivam Chandhok, Shubham Priyadarshan, Anushka Jain, Arun K. Singh, Siddharth Srivastava, Krishna Murthy Jatavallabhula, K. Madhava Krishna
  - Publisher: IIIT Hyderabad, University of British Columbia, University of Tartu, TensorTour Inc, MIT
  - Project Page: [official](https://llmbev.github.io/talk2bev/)
  - Code: [Talk2BEV](https://github.com/llmbev/talk2bev)
  - Publish Date: 2023.10.03
  - Summary:
    - Introduces Talk2BEV, a large visionlanguage model (LVLM) interface for bird’s-eye view (BEV) maps in autonomous driving contexts.
    - Does not require any training or finetuning, relying instead on pre-trained image-language models
    - Develop and release Talk2BEV-Bench, a benchmark encom- passing 1000 human-annotated BEV scenarios, with more than 20,000 questions and ground-truth responses from the NuScenes dataset.

- <a id="DriveGPT4"></a>[DriveGPT4: Interpretable End-to-end Autonomous Driving via Large Language Model](https://arxiv.org/abs/2310.01412)
  - Zhenhua Xu, Yujia Zhang, Enze Xie, Zhen Zhao, Yong Guo, Kenneth K. Y. Wong, Zhenguo Li, Hengshuang Zhao
  - Publisher: The University of Hong Kong, Zhejiang University, Huawei Noah’s Ark Lab, University of Sydney
  - Project Page: [official](https://tonyxuqaq.github.io/projects/DriveGPT4/)
  - Task: Planning/Control + VQA
  - Datasets: 
    - [BDD-X dataset](https://github.com/JinkyuKimUCB/BDD-X-dataset).
  - Publish Date: 2023.10.02
  - Summary:
    - Develop a new visual instruction tuning dataset(based on BDD-X) for interpretable AD assisted by ChatGPT/GPT4.
    - Present a novel multimodal LLM called DriveGPT4(Valley + LLaVA).
  - Metrics: 
    - BLEU4, CIDEr and METETOR, ChatGPT Score.
    - RMSE for control signal prediction.

- <a id="GPT-Driver"></a>[GPT-DRIVER: LEARNING TO DRIVE WITH GPT](https://browse.arxiv.org/abs/2310.01415v1)
  - Jiageng Mao, Yuxi Qian, Hang Zhao, Yue Wang
  - Publisher: University of Southern California, Tsinghua University
  - Task: Planning(Fine-tuning Pre-trained Model)
  - Project: [official](https://pointscoder.github.io/projects/gpt_driver/index.html)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Code: [GPT-Driver](https://github.com/PointsCoder/GPT-Driver)
  - Publish Date: 2023.10.02
  - Summary:
    - Motion planning as a language modeling problem.
    - Align the output of the LLM with human driving behavior through fine-tuning strategies using the OpenAI fine-tuning API.
    - Leverage the LLM to generate driving trajectories.
  - Metrics:
    - L2 metric and Collision rate

- [GAIA-1: A Generative World Model for Autonomous Driving](https://arxiv.org/abs/2309.17080)
  - Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, Gianluca Corrado
  - Publisher: Wayve
  - Task: Generation
  - Datasets: 
    - Training dataset consists of 4,700 hours at 25Hz of proprietary driving data collected in London,
UK between 2019 and 2023. It corresponds to approximately 420M unique images. 
    - Validation dataset contains 400 hours of driving data from runs not included in the training set.
    - text coming from either online narration or offline metadata sources
  - Publish Date: 2023.09.29
  - Summary:
    - Introduce GAIA-1, a generative world model that leverages video(pre-trained DINO), text(T5-large), and action inputs to generate realistic driving scenarios.
    - Serve as a valuable neural simulator, allowing the generation of unlimited data.

- [DiLu: A Knowledge-Driven Approach to Autonomous Driving with Large Language Models](https://arxiv.org/abs/2309.16292)
  - Licheng Wen, Daocheng Fu, Xin Li, Xinyu Cai, Tao Ma, Pinlong Cai, Min Dou, Botian Shi, Liang He, Yu Qiao   **ICLR 2024**
  - Publisher: Shanghai AI Laboratory, East China Normal University, The Chinese University of Hong Kong
  - Publish Date: 2023.09.28
  - Task: Planning
  - Env: 
    - [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
    - [CitySim](https://github.com/ozheng1993/UCF-SST-CitySim-Dataset), a Drone-Based vehicle trajectory dataset.
  - Summary: 
    - Propose the DiLu framework, which combines a Reasoning and a Reflection module to enable the system to perform decision-making based on common-sense knowledge and evolve continuously.

- [SurrealDriver: Designing Generative Driver Agent Simulation Framework in Urban Contexts based on Large Language Model](https://arxiv.org/abs/2309.13193)
  - Ye Jin, Xiaoxi Shen, Huiling Peng, Xiaoan Liu, Jingli Qin, Jiayang Li, Jintao Xie, Peizhong Gao, Guyue Zhou, Jiangtao Gong
  - Keywords: human-AI interaction, driver model, agent, generative AI, large language model, simulation framework
  - Env: [CARLA](https://github.com/carla-simulator)
  - Publisher: Tsinghua University
  - Summary: Propose a generative driver agent simulation framework based on large language models (LLMs), capable of perceiving complex traffic scenarios and providing realistic driving maneuvers.

- [Drive as You Speak: Enabling Human-Like Interaction with Large Language Models in Autonomous Vehicles](https://arxiv.org/abs/2309.10228)
  - Can Cui, Yunsheng Ma, Xu Cao, Wenqian Ye, Ziran Wang
  - Publisher: Purdue University, PediaMed.AI Lab, University of Virginia
  - Task: Planning
  - Publish Date: 2023.09.18
  - Summary:
    - Provide a comprehensive framework for integrating Large Language Models (LLMs) into AD.

- <a id="DriveDreamer"></a>[DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving](https://arxiv.org/abs/2309.09777)
  - Xiaofeng Wang, Zheng Zhu, Guan Huang, Xinze Chen, Jiwen Lu  **ECCV 2024**
  - Publisher: GigaAI, Tsinghua University
  - Task: Generation
  - Project Page: [official](https://drivedreamer.github.io/)
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Publish Date: 2023.09.18
  - Summary:
    - Harness the powerful diffusion model to construct a comprehensive representation of the complex environment.
    - Generate future driving videos and driving policies by a multimodal(text, image, HDMap, Action, 3DBox) world model.

- [Can you text what is happening? Integrating pre-trained language encoders into trajectory prediction models for autonomous driving](https://arxiv.org/abs/2309.05282)
  - Ali Keysan, Andreas Look, Eitan Kosman, Gonca Gürsun, Jörg Wagner, Yu Yao, Barbara Rakitsch
  - Publisher: Bosch Center for Artificial Intelligence, University of Tubingen, 
  - Task: Prediction
  - Datasets: [nuScenes](https://www.nuscenes.org/nuscenes)
  - Publish Date: 2023.09.13
  - Summary:
    - Integrating pre-trained language models as textbased input encoders for the AD trajectory prediction task.
  - Metrics:
    - minimum Average Displacement Error (minADEk)
    - Final Displacement Error (minFDEk)
    - MissRate over 2 meters

- [TrafficGPT: Viewing, Processing and Interacting with Traffic Foundation Models](https://arxiv.org/abs/2309.06719)
  - Siyao Zhang, Daocheng Fu, Zhao Zhang, Bin Yu, Pinlong Cai
  - Publisher: Beihang University, Key Laboratory of Intelligent Transportation Technology and System,  Shanghai Artificial Intelligence Laboratory
  - Task: Planning
  - Code: [official](https://github.com/lijlansg/TrafficGPT.git)
  - Publish Date: 2023.09.13
  - Summary:
    - Present TrafficGPT—a fusion of ChatGPT and traffic foundation models. 
    - Bridges the critical gap between large language models and traffic foundation models by defining a series of prompts.
  
- [HiLM-D: Towards High-Resolution Understanding in Multimodal Large Language Models for Autonomous Driving](https://arxiv.org/abs/2309.05186)
  - Xinpeng Ding, Jianhua Han, Hang Xu, Wei Zhang, Xiaomeng Li
  - Publisher: The Hong Kong University of Science and Technology, Huawei Noah’s Ark Lab
  - Task: Detection + VQA
  - Datasets: [DRAMA](https://usa.honda-ri.com/drama)
  - Publish Date: 2023.09.11
  - Summary:
    - Propose HiLM-D (Towards High-Resolution Understanding in MLLMs for Autonomous Driving), an efficient method to incorporate HR information into MLLMs for the ROLISP task.
    - ROLISP that aims to identify, explain and localize the risk object for the ego-vehicle meanwhile predicting its intention and giving suggestions.
  - Metrics:
    - LLM metrics, BLEU4, CIDEr and METETOR, SPICE.
    - Detection metrics, mIoU, IoUs so on.

- <a id="LanguagePrompt"></a>[Language Prompt for Autonomous Driving](https://arxiv.org/abs/2309.04379)
  - Dongming Wu, Wencheng Han, Tiancai Wang, Yingfei Liu, Xiangyu Zhang, Jianbing Shen
  - Publisher: Beijing Institute of Technology, University of Macau, MEGVII Technology, Beijing Academy of Artificial Intelligence
  - Task: Tracking
  - Code: [official](https://github.com/wudongming97/Prompt4Driving)
  - Datasets: NuPrompt(not open), based on [nuScenes](https://www.nuscenes.org/nuscenes). 
  - Publish Date: 2023.09.08
  - Summary:
    - Propose a new large-scale language prompt set(based on nuScenes) for driving scenes, named NuPrompt(3D object-text pairs).
    - Propose an efficient prompt-based tracking model with prompt reasoning modification on PFTrack, called PromptTrack. 

- [MTD-GPT: A Multi-Task Decision-Making GPT Model for Autonomous Driving at Unsignalized Intersections](https://arxiv.org/abs/2307.16118)
  - Jiaqi Liu, Peng Hang, Xiao Qi, Jianqiang Wang, Jian Sun. *ITSC 2023*
  - Publisher: Tongji University, Tsinghua University
  - Task: Prediction
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Publish Date: 2023.07.30
  - Summary:
    - Design a pipeline that leverages RL algorithms to train single-task decision-making experts and utilize expert data.
    - Propose the MTD-GPT model for multi-task(left-turn, straight-through, right-turn) decision-making of AV at unsignalized intersections.

- [Domain Knowledge Distillation from Large Language Model: An Empirical Study in the Autonomous Driving Domain](https://arxiv.org/abs/2307.11769)
  - Yun Tang, Antonio A. Bruto da Costa, Xizhe Zhang, Irvine Patrick, Siddartha Khastgir, Paul Jennings. *ITSC 2023*
  - Publisher: University of Warwick
  - Task: QA
  - Publish Date: 2023.07.17
  - Summary:
    - Develop a web-based distillation assistant enabling supervision and flexible intervention at runtime by prompt engineering and the LLM ChatGPT.

- [Drive Like a Human: Rethinking Autonomous Driving with Large Language Models](https://browse.arxiv.org/abs/2307.07162)
  - Daocheng Fu, Xin Li, Licheng Wen, Min Dou, Pinlong Cai, Botian Shi, Yu Qiao
  - Publisher: Shanghai AI Lab, East China Normal University
  - Task: Planning
  - Code: [official](https://github.com/PJLab-ADG/DriveLikeAHuman)
  - Env: [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv)
  - Publish Date: 2023.07.14
  - Summary:
    - Identify three key abilities: Reasoning, Interpretation and Memorization(accumulate experience and self-reflection).
    - Utilize LLM in AD as decision-making to solve long-tail corner cases and increase interpretability.
    - Verify interpretability in closed-loop offline data.

- [Language-Guided Traffic Simulation via Scene-Level Diffusion](https://arxiv.org/abs/2306.06344)
  - Ziyuan Zhong, Davis Rempe, Yuxiao Chen, Boris Ivanovic, Yulong Cao, Danfei Xu, Marco Pavone, Baishakhi Ray
  - Publisher: Columbia University, NVIDIA Research, Stanford University, Georgia Tech
  - Task: Diffusion
  - Publish Date: 2023.07.10
  - Summary: 
    - Present CTG++, a language-guided scene-level conditional diffusion model for realistic query-compliant traffic simulation. 
    - Leverage an LLM for translating a user query into a differentiable loss function and propose a scene-level conditional diffusion model (with a spatial-temporal transformer architecture) to translate the loss function into realistic, query compliant trajectories.

- [ADAPT: Action-aware Driving Caption Transformer](https://arxiv.org/abs/2302.00673)
  - Bu Jin, Xinyu Liu, Yupeng Zheng, Pengfei Li, Hao Zhao, Tong Zhang, Yuhang Zheng, Guyue Zhou, Jingjing Liu **ICRA 2023**
  - Publisher: Chinese Academy of Sciences, Tsinghua University, Peking University, Xidian University, Southern University of Science and Technology, Beihang University
  - Code: [ADAPT](https://github.com/jxbbb/ADAPT)
  - Datasets: [BDD-X dataset](https://github.com/JinkyuKimUCB/BDD-X-dataset)
  - Summary:
    - Propose ADAPT, a new end-to-end transformerbased action narration and reasoning framework for
self-driving vehicles.
    - propose a multi-task joint training framework that aligns both the driving action captioning task and the control signal prediction task.
</details>

## WorkShop
<details open>
<summary>Toggle</summary>

- [Large Language and Vision Models for Autonomous Driving(LLVM-AD) Workshop @ WACV 2024](https://llvm-ad.github.io/)
  - Publisher: Tencent Maps HD Map T.Lab, University of Illinois Urbana- Champaign, Purdue University, University of Virginia
  - Challenge 1: MAPLM: A Large-Scale Vision-Language Dataset for Map and Traffic Scene Understanding
    - Datasets: [Download](https://drive.google.com/drive/folders/1cqFjBH8MLeP6nKFM0l7oV-Srfke-Mx1R?usp=sharing)
    - Task: QA
    - Code: https://github.com/LLVM-AD/MAPLM
    - Description: MAPLM combines point cloud BEV (Bird's Eye View) and panoramic images to provide a rich collection of road scenario images. It includes multi-level scene description data, which helps models navigate through complex and diverse traffic environments.
    - Metric:
      - Frame-overall-accuracy (FRM): A frame is considered correct if all closed-choice questions about it are answered correctly.
      - Question-overall-accuracy (QNS): A question is considered correct if its answer is correct.
      - LAN: How many lanes in current road?
      - INT: Is there any road cross, intersection or lane change zone in the main road?
      - QLT: What is the point cloud data quality in current road area of this image?
      - SCN: What kind of road scene is it in the images? (SCN)    
  - Challenge 2: In-Cabin User Command Understanding (UCU)
    - Datasets: [Download](https://github.com/LLVM-AD/ucu-dataset/blob/main/ucu.csv)
    - Task: QA
    - Code: https://github.com/LLVM-AD/ucu-dataset
    - Description: 
      - This dataset focuses on understanding user commands in the context of autonomous vehicles. It contains 1,099 labeled commands. Each command is a sentence that describes a user’s request to the vehicle. 
    - Metric:
      - Command-level accuracy: A command is considered correctly understood if all eight answers are correct.
      - Question-level accuracy: Evaluation at the individual question level.
</details>

## Datasets
<details open>
<summary>Toggle</summary>

```
format:
- [title](dataset link) [links]
  - author1, author2, and author3...
  - keyword
  - experiment environments or tasks
```
- [AnchorReasoning: A Visual Grounding and Causal Reasoning Dataset in Long-Tail Autonomous Driving Scenarios](https://arxiv.org/abs/2609.28366)
  - Zhipeng Bao, Wenjie Zhao, Tianle Zhu, Haohua Que, Chence Yang, Geng Yuan, Qianwen Li
  - Publish Date: 2026.09.23
  - Summary：
    - AnchorReasoning is a visually grounded reasoning dataset built on WOD-E2E, containing 416,119 annotated frames and 395,379 decision-critical elements across four major categories and 19 fine-grained types.
    - Each frame is organized as a visually grounded chain-of-thought (VG-CoT) linking decision-critical element identification and localization, element attributes and implications, driving-action rationale, and action/trajectory planning.
    - A curriculum supervised fine-tuning strategy and object-size-aware grounding metric are introduced; experiments across eight backbones show improved grounded reasoning and trajectory prediction while reducing reasoning tokens and inference latency.

- [CAViAR: A Causal Video Dataset for Fine-Grained Accident Reasoning in Real-World Scenarios](https://arxiv.org/abs/2608.19380)
  - Sparsh Garg, Yi-Wen Chen, Vijay Kumar B G, Abhishek Aich
  - Publisher: NEC Labs America
  - Publish Date: 2026.08.19
  - Code: [CAViAR](https://github.com/nec-labs-ma/CAViAR)
  - Task: Reasoning
  - Summary：
    - CAViAR is a human-annotated dashcam benchmark of 2,249 real-world accident videos from CarCrashDataset (CCD) and Nexar for fine-grained accident reasoning.
    - It provides structured annotations for environmental conditions, accident type, causal explanation, apparent at-fault agent, affected agent, and rule-violation category.
    - Benchmarking state-of-the-art VLMs (Cosmos-Reason2, Qwen3-VL, InternVL3) reveals a Perception-Reasoning Gap in safety-critical driving scenarios.

- [CASCADE: A Spatio-Temporal-Causal Reasoning Representation and Dataset for Driving](https://arxiv.org/abs/2609.07094)
  - Jenny Schmalfuss, Despoina Paschalidou, Simon Gerstenecker, German Ros, Jose M. Alvarez
  - Publish Date: 2026.09.07
  - Task: Reasoning
  - Datasets: [CASCADE](https://huggingface.co/datasets/nvidia/cascade)
  - Summary：
    - Introduces CASCADE (Causal Spatio-Temporal Analysis of Driving Environments), a structured scene representation and human-annotated dataset for machine-verifiable reasoning in driving scenes.
    - Records frame-by-frame actions, locations, and causal dependencies for every interacting actor, enabling reasoning predictions to be scored element by element without relying on (M)LLM judges.
    - Provides comprehensive human annotations for 2,066 PhysicalAI driving clips, including 8.6K time-stamped ego and agent actions, 3.7K causal links, 2.9K potential influences, and 6.1K annotations for agents, objects, traffic lights, and environments.

- [An interactive enhanced driving dataset for autonomous driving](https://arxiv.org/abs/2602.20575)
  - Haojie Feng, Peizhi Zhang, Mengjie Tian, Xinrui Zhang, Zhuoren Li, Junpeng Huang, Xiurong Wang, Junfan Zhu, Jianzhou Wang, Dongxiao Yin, Lu Xiong
  - Publish Date: 2026.02.24
  - Task: VQA
  - Datasets: [IEDD](https://arxiv.org/abs/2602.20575)
  - Summary：
    - Proposes the Interactive Enhanced Driving Dataset (IEDD) to address the sparsity of interactive scenarios and inadequate multimodal alignment for Vision-Language-Action (VLA) models in autonomous driving.
    - Develops a scalable pipeline to mine million-level interactive segments from naturalistic driving data and constructs the IEDD-VQA dataset with synthetic BEV videos where semantic actions are strictly aligned with structured language.
    - Provides benchmark results evaluating ten mainstream Vision Language Models (VLMs) to demonstrate the dataset's reuse value for assessing and fine-tuning the reasoning capabilities of autonomous driving models.
    - 
- [Seeing before Observable: Potential Risk Reasoning in Autonomous Driving via Vision Language Models](https://arxiv.org/abs/2511.22928)
  - Jiaxin Liu, Xiangyu Yan, Liang Peng, Lei Yang, Lingjun Zhang, Yuechen Luo, Yueming Tao, Ashton Yu Xuan Tan, Mu Li, Lei Zhang, Ziqi Zhan, Sai Guo, Hong Wang, Jun Li
  - Publish Date: 2025.11.28
  - Task: VQA
  - Datasets: [PotentialRiskQA](https://arxiv.org/abs/2511.22928)
  - Summary：
    - Introduces PotentialRiskQA, a novel vision-language dataset for reasoning about potential risks in driving before they become observable, with structured annotations of scene descriptions, precursors, and inferred outcomes.
    - Proposes PR-Reasoner, a vision-language-model-based framework tailored for onboard potential risk reasoning, which shows significant performance gains when fine-tuned on the new dataset.

- [CARScenes: Semantic VLM Dataset for Safe Autonomous Driving](https://arxiv.org/abs/2511.10701)
  - Yuankai He, Weisong Shi
  - Publisher: University of Delaware
  - Publish Date: 2025.11.12
  - Project Page: [CARScenes](https://github.com/Croquembouche/CAR-Scenes)
  - Code: [CARScenes](https://github.com/Croquembouche/CAR-Scenes)
  - Summary：
    - CAR-Scenes is a frame-level semantic dataset for training and evaluating Vision-Language Models (VLMs) for interpretable, scene-level understanding in autonomous driving.
    - The dataset provides 5,192 annotated images with a 28-category knowledge base, covering 350+ attributes related to environment, road users, and vehicle behavior, annotated via a GPT-4o-assisted pipeline with human verification.
    - It includes tools for semantic retrieval, risk-aware scenario mining, and reproducible baselines, releasing annotation and analysis scripts to support explainable, data-centric workflows for intelligent vehicles.

- [STRIDE-QA: Visual Question Answering Dataset for Spatiotemporal Reasoning in Urban Driving Scenes](https://arxiv.org/abs/2508.10427)
  - Keishi Ishihara, Kento Sasaki, Tsubasa Takahashi, Daiki Shiono, Yu Yamaguchi
  - Publish Date: 2025.08.14
  - Project Page: [STRIDE-QA](https://turingmotors.github.io/stride-qa/)
  - Task: VQA
  - Datasets: [STRIDE-QA](https://arxiv.org/abs/2508.10427)
  - Summary：
    - STRIDE-QA, a large-scale visual question answering (VQA) dataset for physically grounded spatiotemporal reasoning from an ego-centric perspective, constructed from 100 hours of multi-sensor driving data in Tokyo.
    - The dataset offers 16 million QA pairs over 285K frames with dense, automatically generated annotations, supporting object-centric and ego-centric reasoning through three novel QA tasks requiring spatial localization and temporal prediction.
    - Benchmarks show VLMs fine-tuned on STRIDE-QA achieve dramatic performance gains (55% spatial localization, 28% prediction consistency) compared to near-zero scores from general-purpose VLMs, establishing a foundation for reliable VLMs in autonomous systems.

- [Box-QAymo: Box-Referring VQA Dataset for Autonomous Driving](https://arxiv.org/abs/2507.00525)
  - Djamahl Etchegaray, Yuxia Fu, Zi Huang, Yadan Luo
  - Publish Date: 2025.07.01
  - Project Page: [Box-QAymo](https://djamahl99.github.io/qaymo-pages/)
  - Task: VQA
  - Datasets: [Box-QAymo](https://djamahl99.github.io/qaymo-pages/)
  - Summary：
    - Introduces Box-QAymo, a box-referring VQA dataset and benchmark for evaluating and finetuning VLMs on spatial and temporal reasoning over user-specified objects in driving scenes.
    - Proposes a hierarchical evaluation protocol covering binary sanity checks, attribute prediction, motion understanding, and spatiotemporal reasoning over inter-object dynamics.
    - Provides a foundation for developing more robust and interpretable autonomous driving systems that can communicate effectively with users under real-world conditions.

- [CoVLA: Comprehensive Vision-Language-Action Dataset for Autonomous Driving](https://arxiv.org/pdf/2408.10845)
  - Hidehisa Arai, Keita Miwa, Kento Sasaki, Yu Yamaguchi, Kohei Watanabe, Shunsuke Aoki, Issei Yamamoto **WACV 2025 Oral**
  - Publisher: Turing Inc.
  - Publish Date: 2024.12.02
  - Code: [CoVLA](https://turingmotors.github.io/covla-ad/)
  - Summary:
    - CoVLA (Comprehensive Vision-Language-Action) Dataset, an extensive dataset comprising real-world driving videos spanning more than 80 hours. This dataset leverages a novel, scalable approach based on automated data processing and a caption generation pipeline to generate accurate driving trajectories paired with detailed natural language descriptions of driving environments and maneuvers.
  
- [Rank2Tell: A Multimodal Driving Dataset for Joint Importance Ranking and Reasoning](https://arxiv.org/abs/2309.06597)
  - Enna Sachdeva, Nakul Agarwal, Suhas Chundi, Sean Roelofs, Jiachen Li, Behzad Dariush, Chiho Choi, Mykel Kochenderfer
  - Publisher: Honda Research Institute, Stanford University
  - Publish Date: 2023.09.10
  - Summary:
    - A multi-modal ego-centric dataset for Ranking the importance level and Telling the reason for the importance. 
    - Introduce a joint model for joint importance level ranking and natural language captions generation to benchmark our dataset.

- [DriveLM: Drive on Language](https://github.com/OpenDriveLab/DriveLM)
  - Publisher: Sima, Chonghao and Renz, Katrin and Chitta, Kashyap and Chen, Li and Zhang, Hanxue and Xie, Chengen and Luo, Ping and Geiger, Andreas and Li, Hongyang **ECCV 2024**
  - Dataset: [DriveLM](https://github.com/OpenDriveLab/DriveLM/blob/main/docs/getting_started.md#download-data)
  - Publish Date: 2023.08
  - Summary:
    - Construct dataset based on the nuScenes dataset.
    - Perception questions require the model to recognize objects in the scene. 
    - Prediction questions ask the model to predict the future status of important objects in the scene. 
    - Planning questions prompt the model to give reasonable planning actions and avoid dangerous ones.

- [WEDGE: A multi-weather autonomous driving dataset built from generative vision-language models](https://browse.arxiv.org/abs/2305.07528)
  - Aboli Marathe, Deva Ramanan, Rahee Walambe, Ketan Kotecha. **CVPR 2023**
  - Publisher: Carnegie Mellon University, Symbiosis International University
  - Dataset: [WEDGE](https://github.com/Infernolia/WEDGE)
  - Publish Date: 2023.05.12
  - Summary:
    - A multi-weather autonomous driving dataset built from generative vision-language models.

- [NuScenes-QA: A Multi-modal Visual Question Answering Benchmark for Autonomous Driving Scenario](https://arxiv.org/abs/2305.14836)
  - Tianwen Qian, Jingjing Chen, Linhai Zhuo, Yang Jiao, Yu-Gang Jiang
  - Publisher: Fudan University
  - Dataset: [NuScenes-QA](https://github.com/qiantianwen/NuScenes-QA)
  - Summary:
    - NuScenes-QA provides 459,941 question-answer pairs based on the 34,149 visual scenes, with 376,604 questions from 28,130 scenes used for training, and 83,337 questions from 6,019 scenes used for testing, respectively.
    - The multi-view images and point clouds are first processed by the feature extraction backbone
to obtain BEV features.

- [DRAMA: Joint Risk Localization and Captioning in Driving](https://arxiv.org/abs/2209.10767)
  - Srikanth Malla, Chiho Choi, Isht Dwivedi, Joon Hee Choi, Jiachen Li
  - Publisher: 
  - Datasets: [DRAMA](https://usa.honda-ri.com/drama#Introduction)
  - Summary:
    - Introduce a novel dataset DRAMA that provides linguistic descriptions (with the focus on reasons) of driving risks associated with important objects and that can be used to evaluate a range of visual captioning capabilities in driving scenarios.

- [Language Prompt for Autonomous Driving](https://arxiv.org/abs/2309.04379)
  - Datasets: Nuprompt(Not open)
  - [Previous summary](#LanguagePrompt)

- [Driving with LLMs: Fusing Object-Level Vector Modality for Explainable Autonomous Driving](https://browse.arxiv.org/abs/2310.01957)
  - Datasets: [official](https://github.com/wayveai/Driving-with-LLMs/tree/main/data), data collection using RL experts in simulator.
  - [Previous summary](#DrivingwithLLMs)

- [Textual Explanations for Self-Driving Vehicles](https://arxiv.org/abs/1807.11546)
  - Jinkyu Kim, Anna Rohrbach, Trevor Darrell, John Canny, Zeynep Akata **ECCV 2018**.
  - Publisher: University of California, Berkeley, Saarland Informatics Campus, University of Amsterdam
  - [BDD-X dataset](https://github.com/JinkyuKimUCB/BDD-X-dataset)

- [Grounding Human-To-Vehicle Advice for Self-Driving Vehicles](https://arxiv.org/abs/1911.06978)
  - Jinkyu Kim, Teruhisa Misu, Yi-Ting Chen, Ashish Tawari, John Canny **CVPR 2019**
  - Publisher: UC Berkeley, Honda Research Institute USA, Inc.
  - [HAD dataset](https://usa.honda-ri.com/had)
</details>


## License

Awesome LLM for Autonomous Driving Resources is released under the Apache 2.0 license.
