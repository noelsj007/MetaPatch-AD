PRESENTATION SCRIPT
Unified Framework for Concept Drift in Adaptive Forecasting
Noel S Jacob
Estimated duration: 18-20 minutes


-------------------------------------------------------------------
SLIDE 1: TITLE SLIDE (30 seconds)
-------------------------------------------------------------------

Good day. My name is Noel S Jacob, and today I will be presenting my thesis titled "Unified Framework for Concept Drift in Adaptive Forecasting." This research addresses a fundamental challenge in deploying machine learning models for time-series forecasting: what happens when the data your model was trained on no longer looks like the data it encounters in the real world.


-------------------------------------------------------------------
SLIDE 2: THE PROBLEM (1 minute)
-------------------------------------------------------------------

Let me begin by explaining the core problem. In time-series forecasting, we train models on historical data and then deploy them to make predictions about the future. This works well as long as the statistical properties of the data remain stable. However, in the real world, data distributions change over time. This phenomenon is called concept drift.

Consider an electricity transformer monitoring system. The sensors measuring temperature and load may degrade gradually over months. Seasonal changes alter energy consumption patterns. Equipment failures cause sudden shifts in the readings. In all of these cases, the model's predictions become increasingly inaccurate because the data it was trained on no longer represents the current reality.

The critical issue is that state-of-the-art forecasting models, including PatchTST and iTransformer, all assume that test-time data follows the same distribution as training data. When this assumption is violated, their performance degrades, and they have no built-in mechanism to detect or respond to this degradation.


-------------------------------------------------------------------
SLIDE 3: RESEARCH OBJECTIVES (45 seconds)
-------------------------------------------------------------------

This research set out to answer three specific questions. First, can lightweight adapter modules, comprising only a small fraction of the total model parameters, enable effective online adaptation when concept drift occurs? Second, does pre-optimising these adapters using meta-learning, specifically the MAML algorithm, provide additional benefit over a simpler initialisation strategy? And third, how does the choice of drift detection algorithm and the type of drift pattern affect the framework's performance?

To answer these questions, I designed, implemented, and evaluated a unified framework that combines a frozen Transformer backbone with trainable adapter modules and statistical drift detection.


-------------------------------------------------------------------
SLIDE 4: EVOLUTION OF FORECASTING (1 minute)
-------------------------------------------------------------------

To understand where this research sits, let me briefly trace the evolution of time-series forecasting. The field began with classical statistical methods like ARIMA in the 1970s, which modelled linear relationships but assumed stationary data. In 1997, Long Short-Term Memory networks introduced gated memory cells that could capture longer temporal dependencies, but they processed data sequentially, which was slow and still limited in effective memory span.

The Transformer architecture, introduced by Vaswani and colleagues in 2017, changed everything by replacing sequential processing with self-attention, allowing every position in a sequence to directly attend to every other position. However, early Transformer adaptations for time series treated each individual timestep as a token, which was computationally expensive and semantically poor.

The breakthrough came with PatchTST in 2023, which grouped consecutive timesteps into patches, creating richer tokens that preserved local temporal structure while dramatically reducing computational cost. PatchTST achieved state-of-the-art results across multiple benchmarks. However, like all its predecessors, PatchTST assumes stationary data and has no mechanism for handling concept drift.


-------------------------------------------------------------------
SLIDE 5: CONCEPT DRIFT DETECTION TIMELINE (1 minute)
-------------------------------------------------------------------

In a parallel research thread, the data-stream mining community has been developing methods to detect concept drift since the 1950s. Page introduced the Cumulative Sum algorithm, or CUSUM, in 1954 for quality control in manufacturing. The key insight was that even small persistent shifts, invisible in any single observation, would eventually accumulate sufficient cumulative evidence to be detected.

In 2004, Gama introduced the Drift Detection Method, or DDM, which was the first to monitor a machine learning model's own error rate as a proxy for distributional change. In 2007, Bifet and Gavalda introduced ADWIN, which provided distribution-free detection using adaptive windows and Hoeffding bounds. The Page-Hinkley test adapted the original CUSUM concept for online data streams with a forgetting factor. More recently, KSWIN in 2020 applied the Kolmogorov-Smirnov test to detect changes in any aspect of the distribution.

However, the critical gap across all of these methods is that they only detect drift. They do not adapt the model. Detection without adaptation simply tells you that your model is failing, without providing a remedy.


-------------------------------------------------------------------
SLIDE 6: RESEARCH GAP (45 seconds)
-------------------------------------------------------------------

This brings us to the research gap that this study addresses. On one side, we have powerful Transformer-based forecasting models that achieve excellent accuracy but assume stationary data. On the other side, we have sophisticated drift detection algorithms that can identify distributional change but have no connection to the downstream model.

Existing adaptation strategies, such as full model retraining or maintaining ensembles of multiple models, are either too slow, too expensive, or too memory-intensive for real-time applications. This study bridges this gap by integrating a frozen PatchTST backbone, lightweight trainable adapter modules, and statistical drift detection into a single unified framework.


-------------------------------------------------------------------
SLIDE 7: FRAMEWORK ARCHITECTURE (1.5 minutes)
-------------------------------------------------------------------

Let me now walk you through the architecture of the proposed framework. The input is a multivariate time series with 96 timesteps across 7 sensor variables. The first step is channel independence, where each variable is separated and processed independently through the same Transformer encoder.

Each univariate series is then segmented into 11 overlapping patches of 16 timesteps each, with a stride of 8. These patches are projected into a 128-dimensional latent space, creating semantically rich tokens that preserve local temporal structure.

These patch tokens then pass through a stack of 3 Transformer encoder layers. Each layer applies multi-head self-attention, which allows every patch to gather information from every other patch, followed by a feed-forward network that applies non-linear transformations. Critically, after the feed-forward network in each layer, an adapter module is injected. This is where drift adaptation happens.

After the three encoder layers, the output is flattened and passed through a linear prediction head that produces the 24-step forecast.

The key design decision is the separation of concerns: the backbone, containing 1.08 million parameters, is completely frozen after initial training. Only the adapter modules, containing 17,616 parameters, or 1.60 percent of the total, are updated during online adaptation. This preserves the backbone's learned representations while providing a lightweight, rapidly tuneable mechanism for drift compensation.


-------------------------------------------------------------------
SLIDE 8: ADAPTER MODULE DESIGN (1 minute)
-------------------------------------------------------------------

The adapter module follows a residual bottleneck architecture with a recurrent component. The input, a 128-dimensional representation from the Transformer layer, is first down-projected to a 16-dimensional bottleneck through a linear layer and GELU activation. This 8-fold compression forces the adapter to learn a compact correction signal.

The compressed representation then passes through a GRU recurrent cell. The GRU is the critical innovation for time-series adaptation: it enables the adapter to model temporal dependencies in the correction signal. Under gradual drift, for example, the required correction may increase progressively across patches, a pattern that a non-recurrent adapter could not capture.

The GRU output is then up-projected back to 128 dimensions and added to the original input through a residual connection. Critically, the up-projection layer is zero-initialised, meaning that when the adapter is first attached, it contributes exactly zero to the backbone's output. The model behaves identically to the original backbone until online training introduces non-zero values. This zero-initialisation turned out to be one of the most important design decisions in the entire framework, as I will discuss in the results.


-------------------------------------------------------------------
SLIDE 9: THREE-PHASE PIPELINE (1 minute)
-------------------------------------------------------------------

The experimental pipeline consists of three phases. In Phase 1, baseline training, the PatchTST backbone is trained on 12 months of stationary ETTh1 data using standard supervised learning with MSE loss. After training, all backbone parameters are frozen permanently.

In Phase 2, meta-learning, the adapter modules are attached to the frozen backbone and their initialisation is optimised using First-Order MAML. Over 500 episodes, the adapters are exposed to randomly generated drift patterns. Each episode consists of a support set, where the adapters take 5 gradient steps to adapt, and a query set, where the post-adaptation performance is evaluated. The outer loop updates the initialisation to maximise post-adaptation performance across all episodes.

In Phase 3, online evaluation, the complete system is deployed in a test-then-train protocol on drifted test data. At each timestep, the model predicts, the true value is revealed, the prediction error is fed to the drift detector, and if drift is detected, the adapters are fine-tuned for 5 gradient steps on a replay buffer of the 32 most recent samples.


-------------------------------------------------------------------
SLIDE 10: HOW SELF-ATTENTION WORKS (1 minute)
-------------------------------------------------------------------

Let me explain the self-attention mechanism that powers the Transformer encoder. Self-attention computes the relationship between every pair of patch tokens through the formula: Attention equals softmax of Q times K transpose, divided by the square root of d_k, multiplied by V.

The computation proceeds in four stages. First, the Query and Key matrices are multiplied to produce a compatibility score matrix, where each entry measures how strongly one patch should attend to another. Second, these scores are scaled by the square root of the key dimension to prevent the values from becoming too large, which would cause the softmax to saturate and block gradient flow. Third, softmax normalisation converts each row into a probability distribution that sums to one. Fourth, these attention weights are multiplied with the Value matrix to produce the output, where each patch's new representation is a weighted sum of all other patches' values.

The key advantage for time-series forecasting is the global receptive field: every patch can directly access information from every other patch in a single layer, capturing both short-range and long-range temporal dependencies.


-------------------------------------------------------------------
SLIDE 11: MULTI-HEAD ATTENTION (45 seconds)
-------------------------------------------------------------------

Rather than computing a single attention function, the model uses 8 parallel attention heads, each with its own learned projection matrices. Different heads can specialise in different types of relationships. In the time-series context, one head might learn to attend to patches at regular periodic intervals, capturing daily or weekly cycles. Another head might focus on the most recent patches, modelling autoregressive dependencies. A third might attend to patches with similar magnitudes, capturing amplitude correlations.

The outputs of all 8 heads are concatenated and projected back to 128 dimensions. This multi-head design provides representational diversity while keeping the per-head computation efficient with only 16 dimensions per head.


-------------------------------------------------------------------
SLIDE 12: ADWIN VS PAGE-HINKLEY (1 minute)
-------------------------------------------------------------------

The framework implements two drift detection algorithms. ADWIN, or Adaptive Windowing, maintains a variable-length window of recent prediction errors. It tests every possible split of this window into two sub-windows and uses the Hoeffding inequality to determine whether the means of the two sub-windows are statistically different. When they are, drift is declared and the older data is discarded. ADWIN's strength is its adaptive memory: the window grows during stable periods and shrinks during drift.

The Page-Hinkley test takes a different approach. It maintains a running cumulative sum of deviations from the observed mean. When this cumulative deviation exceeds a threshold, drift is declared. The test includes a forgetting factor that gradually down-weights very old observations. Page-Hinkley's strength is its cumulative evidence mechanism: even small persistent shifts are eventually detected because the cumulative sum grows linearly over time.

Both detectors monitor the same signal: the per-step MSE loss between the model's prediction and the revealed ground truth.


-------------------------------------------------------------------
SLIDE 13: DETECTION-ADAPTATION PIPELINE (30 seconds)
-------------------------------------------------------------------

The detection-adaptation pipeline works as follows. At each timestep, the model makes a prediction. The true value is revealed and the MSE error is computed. This error is passed to the drift detector. If the detector signals drift, the adapter parameters are fine-tuned for 5 gradient steps using Adam optimisation on the 32 most recent samples. After adaptation, the detector is reset to avoid immediate re-triggering, and the model returns to evaluation mode. This cycle repeats for every timestep in the test stream.


-------------------------------------------------------------------
SLIDE 14: ABLATION 1 - ADAPTER INITIALISATION (1.5 minutes)
-------------------------------------------------------------------

Now let me present the results. The first ablation study compared three configurations under sudden drift: a frozen backbone with no adapters, adapters with random initialisation, and adapters with MAML-learned initialisation.

The results show that the adapter-equipped model with random initialisation achieved the lowest Mean MSE of 0.8345, representing a 12.7 percent reduction compared to the no-adapters baseline of 0.9555. This confirms the central hypothesis: lightweight adapters comprising only 1.60 percent of the total parameters are sufficient for effective online drift adaptation.

The surprising finding is that MAML-initialised adapters, with an MSE of 0.9338, did not outperform the randomly initialised adapters. This difference was statistically significant across all three tests: the Diebold-Mariano test yielded a p-value of 0.0038, the paired t-test yielded p less than 0.0001, and the Wilcoxon signed-rank test also yielded p less than 0.0001.

The no-adapters configuration triggered 32 drift detections with a mean recovery time of 38.5 steps, while random initialisation triggered only 25 detections with a recovery time of 31.8 steps. The reduced detection count when adapters are enabled indicates that successful adaptation prevents the detector from repeatedly triggering on the same underlying distributional shift.


-------------------------------------------------------------------
SLIDE 15: ABLATION 2 - DRIFT DETECTOR COMPARISON (1 minute)
-------------------------------------------------------------------

The second ablation study compared ADWIN and the Page-Hinkley test. The Page-Hinkley test outperformed ADWIN across all metrics: lower Mean MSE of 0.8414 versus 0.8801, and dramatically faster recovery of 6.8 steps versus 26.0 steps. This represents a 73.8 percent reduction in recovery time.

The superior performance stems from Page-Hinkley's cumulative sum mechanism, which progressively accumulates evidence of distributional deviation and responds quickly to sustained shifts. ADWIN's window-splitting approach requires sufficient data in both sub-windows to establish statistical confidence, introducing detection latency that allows errors to compound before adaptation is triggered.

ADWIN also detected 32 drift events compared to Page-Hinkley's 29, suggesting a slightly higher false positive rate. Each false detection triggers an unnecessary adaptation cycle that can perturb otherwise well-calibrated adapter parameters, partially explaining ADWIN's higher overall error.


-------------------------------------------------------------------
SLIDE 16: ABLATION 3 - DRIFT TYPE (1 minute)
-------------------------------------------------------------------

The third ablation study evaluated the framework under two qualitatively different drift patterns: sudden drift, which introduces an instantaneous mean shift of plus 2.0 with a 1.5 times variance scaling, and gradual drift, which applies a linear ramp from 0 to plus 3.0 over 1,000 timesteps.

The framework achieved a Mean MSE of 0.4695 under gradual drift compared to 0.8691 under sudden drift, a 46.0 percent reduction. This substantial difference reflects the inherent advantage of incremental change: under gradual drift, each detection-adaptation cycle only needs to correct a small perturbation, while under sudden drift, the full magnitude of the shift must be accommodated in a single adaptation event.

The framework detected 14 drift events under gradual drift versus 28 under sudden drift, and recovery was faster: 12.1 steps versus 28.7 steps. Importantly, the same model configuration, detector settings, and adaptation hyperparameters were used for both scenarios without any per-scenario tuning, demonstrating the framework's generality.


-------------------------------------------------------------------
SLIDE 17: WHY RANDOM INIT BEAT MAML (1 minute)
-------------------------------------------------------------------

The finding that randomly initialised adapters outperformed MAML deserves careful analysis. Three factors explain this outcome.

First, there was a domain gap between the meta-training task distribution and the evaluation drift pattern. The meta-training used random affine transformations, while the evaluation used a specific sudden shift-and-scale pattern. MAML optimises for average performance across the task distribution, which may compromise performance on any single specific pattern.

Second, First-Order MAML discards second-order gradient information, which encodes the curvature of the loss landscape. This curvature information may be important for finding initialisations that are truly positioned for rapid descent in any task-specific direction.

Third, and most importantly, the zero-initialised up-projection in the adapter architecture means that newly attached adapters contribute exactly zero to the backbone's output. This provides a perfectly neutral starting point from which online gradient descent can navigate freely toward the optimal configuration for any drift pattern. The MAML initialisation, by contrast, introduces a non-zero prior that the online adaptation must first partially overcome.

This finding is a valuable contribution: it demonstrates that in online adaptation settings with adequate gradient budgets, simple zero initialisation can be a surprisingly strong baseline.


-------------------------------------------------------------------
SLIDE 18: KEY INSIGHTS (45 seconds)
-------------------------------------------------------------------

Let me summarise the key insights from the results. The adapter-based approach provides a practical middle path between doing nothing and full model retraining. Updating only 1.60 percent of parameters achieves meaningful drift compensation while preserving the backbone's learned representations entirely.

Page-Hinkley's cumulative evidence mechanism makes it the recommended detector for production deployment, as its faster detection translates directly to reduced cumulative forecasting error. The framework's strong performance under gradual drift is particularly encouraging, as gradual drift, such as sensor degradation and seasonal shifts, is the most common form of distributional change in real-world industrial applications.


-------------------------------------------------------------------
SLIDE 19: CONTRIBUTIONS TO KNOWLEDGE (1 minute)
-------------------------------------------------------------------

This research makes five contributions to knowledge. First, it presents the first unified framework that integrates a Transformer backbone, parameter-efficient adapters, and statistical drift detection into a single coherent architecture for time-series forecasting.

Second, it provides empirical validation that only 1.60 percent of a model's parameters are sufficient to achieve a 12.7 percent MSE reduction under concept drift, establishing a concrete efficiency benchmark.

Third, the finding that zero-initialised adapters outperform MAML initialisation challenges the prevailing assumption that meta-learned initialisations are universally superior, identifying specific conditions where simpler strategies are preferable.

Fourth, it provides the first comparison of ADWIN and Page-Hinkley as integrated trigger mechanisms within a neural network adaptation pipeline, rather than in isolation.

Fifth, the complete experimental pipeline is implemented as a modular, reproducible codebase with fixed random seeds, enabling exact reproduction and extension of all results.


-------------------------------------------------------------------
SLIDE 20: LIMITATIONS (30 seconds)
-------------------------------------------------------------------

I want to be transparent about the limitations. All experiments used a single dataset, ETTh1, with synthetically injected drift. The meta-learning phase used First-Order MAML rather than full second-order MAML due to computational constraints. Only two drift types, sudden and gradual, were evaluated. These limitations define clear directions for future work.


-------------------------------------------------------------------
SLIDE 21: SHORT-TERM FUTURE WORK (45 seconds)
-------------------------------------------------------------------

In the short term, I recommend evaluating full second-order MAML to determine whether the curvature information it provides changes the comparison with zero initialisation. Alternative meta-learning algorithms such as Reptile and ANIL should also be investigated, as their different optimisation dynamics may be better suited to the adapter architecture. The meta-training task distribution should be enriched with realistic drift patterns derived from real-world data rather than random transformations. Additional drift scenarios including recurring, incremental, and mixed-mode drift should be implemented and evaluated.


-------------------------------------------------------------------
SLIDE 22: LONG-TERM VISION (45 seconds)
-------------------------------------------------------------------

In the longer term, the framework should be evaluated across multiple benchmark datasets including ETTh2, Weather, Electricity, and Traffic to assess generalisation. Evaluation on datasets with naturally occurring drift would provide ecologically valid assessment. Adaptive detection thresholds that automatically calibrate sensitivity based on recent error statistics would eliminate the need for manual tuning. Context-conditioned adapters that modulate their behaviour based on temporal context, such as time of day or day of week, could improve adaptation precision. Finally, deployment benchmarks on edge devices and long-horizon streaming evaluation over millions of timesteps are needed to confirm production readiness.


-------------------------------------------------------------------
SLIDE 23: FINAL SUMMARY (45 seconds)
-------------------------------------------------------------------

In conclusion, this study demonstrates that concept drift in time-series forecasting can be handled efficiently through three integrated components: a frozen PatchTST Transformer backbone that preserves learned representations, lightweight recurrent adapter modules that provide parameter-efficient online adaptation using only 1.60 percent of the model's parameters, and statistical drift detection that triggers adaptation only when genuine distributional change occurs.

The framework achieves a 12.7 percent MSE reduction under sudden drift and 46.0 percent lower error under gradual drift. The Page-Hinkley detector is recommended for its 73.8 percent faster recovery times. And the surprising effectiveness of zero-initialised adapters highlights that elegant simplicity can outperform sophisticated meta-learning when the architectural design provides an inherently strong starting point.


-------------------------------------------------------------------
SLIDE 24: THANK YOU (15 seconds)
-------------------------------------------------------------------

Thank you for your time and attention. I am happy to take any questions.

-------------------------------------------------------------------
END OF SCRIPT
Total estimated duration: 18-20 minutes
-------------------------------------------------------------------
