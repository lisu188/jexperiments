package com.lis.neuro

import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.SplittableRandom
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.roundToInt

internal enum class ArchitectureEvaluation(val label: String) {
  TRAINING_FIT("Training RMSE"),
  VALIDATION("Validation RMSE");

  override fun toString() = label
}

internal enum class ArchitecturePolicy(val label: String) {
  SMALLEST_MEETING_TARGET("Smallest meeting target"),
  SMALLEST_NEAR_BEST("Smallest near best"),
  LOWEST_RMSE("Lowest RMSE");

  override fun toString() = label
}

internal enum class ArchitectureTermination {
  COMPLETED,
  TRIAL_BUDGET,
  TIME_LIMIT,
  CANCELLED,
  NEIGHBOURHOODS_EXHAUSTED,
  MEMORY_LIMIT,
}

internal enum class ArchitectureTrialState {
  COMPLETED,
  FAILED,
  CANCELLED,
  PRUNED,
}

internal enum class ArchitectureExecution {
  REFERENCE,
  OPTIMIZED,
  BATCHED,
}

internal enum class ArchitectureTrialRoute {
  SESSION,
  COHORT,
  TENSORFLOW_QUEUE,
  TENSOR_BATCH,
}

internal enum class ArchitectureBudgetPolicy(private val label: String) {
  FULL("Full budget"),
  SUCCESSIVE_HALVING("Prune weak trials");

  override fun toString() = label
}

internal class NetworkArchitecture(hidden: List<Int>) {
  val hidden: List<Int> = java.util.List.copyOf(hidden)
  private val shape = NeuroTopologyConfig.topology(this.hidden.toIntArray())
  val parameters: Int = NumericInputs.parameterCount(shape)

  fun topology(): IntArray = shape.copyOf()

  override fun equals(other: Any?): Boolean = other is NetworkArchitecture && hidden == other.hidden

  override fun hashCode(): Int = hidden.hashCode()

  override fun toString(): String = NeuroTopologyConfig.label(shape)
}

internal class ArchitectureSearchConfig(
  val minLayers: Int = 1,
  val maxLayers: Int = 3,
  val minWidth: Int = 1,
  val maxWidth: Int = 8,
  val maxParameters: Int = 256,
  seeds: List<Long> = listOf(1, 42, 123, 999, 2026),
  val maxEpochs: Int = 10_000,
  val checkEvery: Int = 25,
  val targetRmse: Double = 0.05,
  val requiredSuccesses: Int = 4,
  val nearBestTolerance: Double = 0.005,
  val policy: ArchitecturePolicy = ArchitecturePolicy.SMALLEST_MEETING_TARGET,
  val hyperParameters: Neuro.HyperParameters = Neuro.HyperParameters(0.6, 0.2, 1.0, 42),
  val parallelism: Int = minOf(4, maxOf(1, Runtime.getRuntime().availableProcessors() - 1)),
  val maxTrials: Int = 10_000,
  val timeLimitSeconds: Long = 0,
  val strategy: ArchitectureSearchStrategy = ArchitectureSearchStrategy.ADAPTIVE,
  initialHidden: List<Int>? = null,
  val searchSeed: Long = 42,
  val restartAfter: Int = 12,
  val maxRestarts: Int = 4,
  val backend: TrainingBackend = TrainingBackend.CPU,
  val precision: Neuro.TrainingPrecision = Neuro.TrainingPrecision.FP64,
  val batchSize: Int = 1,
  val engine: TrainingEngine = TrainingEngine.REFERENCE,
  val execution: ArchitectureExecution = ArchitectureExecution.REFERENCE,
  val budgetPolicy: ArchitectureBudgetPolicy = ArchitectureBudgetPolicy.FULL,
  val reductionFactor: Int = 3,
  val initialEpochs: Int = minOf(maxEpochs, maxOf(checkEvery, 25)),
  val modelsPerBatch: Int = 128,
) {
  val seeds: List<Long> = java.util.List.copyOf(seeds)
  val initialHidden: List<Int>? = initialHidden?.let { java.util.List.copyOf(it) }

  init {
    require(minLayers > 0 && maxLayers >= minLayers) {
      "Hidden layer bounds must be positive and ordered."
    }
    require(minWidth > 0 && maxWidth >= minWidth) { "Width bounds must be positive and ordered." }
    require(
      engine != TrainingEngine.SMALL ||
        minLayers <= 4 && listOf(4, 8, 16).any { it in minWidth..maxWidth },
    ) {
      "Compact search bounds must include 1–4 hidden layers with widths 4, 8 or 16."
    }
    require(maxParameters > 0) { "Parameter budget must be positive." }
    require(this.seeds.isNotEmpty() && this.seeds.distinct().size == this.seeds.size) {
      "Use a nonempty list of distinct seeds."
    }
    require(maxEpochs > 0 && checkEvery in 1..maxEpochs) {
      "Check interval must be positive and within the epoch budget."
    }
    require(targetRmse.isFinite() && targetRmse >= 0.0) {
      "Target RMSE must be finite and non-negative."
    }
    require(requiredSuccesses in 1..this.seeds.size) {
      "Required successes must be between 1 and the seed count."
    }
    require(nearBestTolerance.isFinite() && nearBestTolerance >= 0.0) {
      "Near-best tolerance must be finite and non-negative."
    }
    require(parallelism > 0) { "Parallelism must be positive." }
    require(modelsPerBatch in 1..1024) { "Models per training batch must be between 1 and 1,024." }
    require(initialEpochs > 0) { "Initial training epochs must be positive." }
    require(reductionFactor in 2..8) { "Pruning factor must be between 2 and 8." }
    require(
      budgetPolicy == ArchitectureBudgetPolicy.FULL || execution == ArchitectureExecution.BATCHED,
    ) {
      "Pruning requires batched TensorFlow search."
    }
    require(batchSize > 0) { "Batch size must be positive." }
    require(maxTrials >= this.seeds.size) { "Trial budget must fit at least one full seed group." }
    require(restartAfter > 0 && maxRestarts >= 0) {
      "Restart interval must be positive and restart count non-negative."
    }
    this.initialHidden?.let { NeuroTopologyConfig.topology(it.toIntArray()) }
    require(timeLimitSeconds >= 0) { "Time limit must be non-negative; 0 means unlimited." }
  }

  internal val supportedMaxLayers: Int
    get() = if (engine == TrainingEngine.SMALL) minOf(4, maxLayers) else maxLayers

  internal val usesTensorFlowQueue: Boolean
    get() =
      execution == ArchitectureExecution.OPTIMIZED &&
        engine == TrainingEngine.SMALL &&
        backend == TrainingBackend.GPU

  internal val concurrentModels: Int
    get() =
      when {
        execution == ArchitectureExecution.BATCHED -> maxOf(modelsPerBatch, seeds.size)
        usesTensorFlowQueue -> 64
        else -> parallelism
      }

  internal fun widthChoices(): Iterable<Int> =
    if (engine == TrainingEngine.SMALL) listOf(4, 8, 16).filter { it in minWidth..maxWidth }
    else minWidth..maxWidth

  internal fun acceptsArchitecture(architecture: NetworkArchitecture): Boolean =
    architecture.hidden.size in minLayers..supportedMaxLayers &&
      architecture.hidden.all { it in minWidth..maxWidth } &&
      architecture.parameters <= maxParameters &&
      (engine != TrainingEngine.SMALL || SmallNetworkShape.supports(architecture.topology()))

  fun minimumArchitecture(): NetworkArchitecture {
    val width = widthChoices().first()
    val base = 4L * width + 1
    val added = (width.toLong() + 1) * width
    require(base <= maxParameters && minLayers.toLong() - 1 <= (maxParameters - base) / added) {
      "No architecture fits these bounds and parameter limit."
    }
    val runtime = Runtime.getRuntime()
    val available = runtime.maxMemory() - runtime.totalMemory() + runtime.freeMemory()
    require((base + (minLayers - 1) * added) * 64 <= available / 2) {
      "Insufficient JVM heap for the minimum topology."
    }
    return NetworkArchitecture(List(minLayers) { width })
  }

  fun startingArchitecture(): NetworkArchitecture {
    val minimum = minimumArchitecture()
    val initial = initialHidden?.let { NetworkArchitecture(it) } ?: return minimum
    return initial.takeIf(::acceptsArchitecture) ?: minimum
  }

  fun plannedTrials(): Int =
    if (strategy == ArchitectureSearchStrategy.EXHAUSTIVE) {
      minOf(architectures().size, maxTrials / seeds.size) * seeds.size
    } else {
      require(startingArchitecture().parameters.toLong() * seeds.size <= 8_000_000L) {
        "Initial checkpoint storage exceeds the parameter budget."
      }
      maxTrials / seeds.size * seeds.size
    }

  fun architectures(): List<NetworkArchitecture> {
    val result = ArrayList<NetworkArchitecture>()
    val widths = ArrayList<Int>()
    var visited = 0
    fun visit(previous: Int, accumulated: Long) {
      check(++visited <= 100_000) {
        "Search space is too large to enumerate. Narrow the depth, width or parameter limit."
      }
      if (widths.size >= minLayers && accumulated + previous + 1 <= maxParameters) {
        require(result.size < 4096) { "More than 4,096 architectures. Narrow the search space." }
        result += NetworkArchitecture(widths)
      }
      if (widths.size == supportedMaxLayers) return
      for (width in widthChoices()) {
        val next = accumulated + (previous.toLong() + 1) * width
        if (next + width + 1 > maxParameters) break
        widths += width
        visit(width, next)
        widths.removeAt(widths.lastIndex)
      }
    }
    visit(2, 0L)
    require(result.isNotEmpty()) { "No architecture fits these bounds and parameter limit." }
    val sorted = result.sortedWith(ARCHITECTURE_ORDER)
    val planned = sorted.take(maxTrials / seeds.size)
    require(planned.sumOf { it.parameters.toLong() } * seeds.size <= 8_000_000L) {
      "Checkpoint storage would exceed 8 million parameters. Reduce the space, seeds or trial budget."
    }
    return sorted
  }

  companion object {
    val ARCHITECTURE_ORDER: Comparator<NetworkArchitecture> =
      compareBy<NetworkArchitecture> { it.parameters }
        .thenBy { it.hidden.size }
        .thenBy {
          it.hidden.joinToString(",") { width -> "%03d".format(java.util.Locale.ROOT, width) }
        }
  }
}

internal class ArchitectureSearchData
private constructor(
  training: List<NeuroLearningSets.Sample>,
  validation: List<NeuroLearningSets.Sample>,
  val evaluation: ArchitectureEvaluation,
  val label: String,
  val splitSeed: Long,
  val validationFraction: Double,
) {
  val training: List<NeuroLearningSets.Sample> = java.util.List.copyOf(training)
  val validation: List<NeuroLearningSets.Sample> = java.util.List.copyOf(validation)
  val fingerprint: String
  private val sharedDatasets by lazy {
    Neuro.SharedDatasets.fromSamples(this.training, this.validation)
  }

  init {
    require(this.training.isNotEmpty()) { "Add training samples before starting a search." }
    require(this.training.size + this.validation.size <= 100_000) {
      "Search supports at most 100,000 samples."
    }
    require(evaluation == ArchitectureEvaluation.TRAINING_FIT || this.validation.isNotEmpty()) {
      "Validation samples are required."
    }
    val digest = MessageDigest.getInstance("SHA-256")
    digest.update(evaluation.name.toByteArray(Charsets.UTF_8))
    val buffer = ByteBuffer.allocate(24)
    for (group in listOf(this.training, this.validation)) {
      digest.update(ByteBuffer.allocate(4).putInt(group.size).array())
      for (sample in group) {
        buffer.clear()
        buffer.putDouble(sample.x).putDouble(sample.y).putDouble(sample.target)
        digest.update(buffer.array())
      }
    }
    fingerprint =
      digest.digest().joinToString("") { "%02x".format(java.util.Locale.ROOT, it.toInt() and 255) }
  }

  fun newNetwork(
    architecture: NetworkArchitecture,
    parameters: Neuro.HyperParameters,
    seed: Long,
  ): Neuro =
    Neuro(architecture.topology(), parameters.withSeed(seed)).attachSharedDatasets(sharedDatasets)

  fun score(network: Neuro): Double =
    if (evaluation == ArchitectureEvaluation.TRAINING_FIT) network.trainingError()
    else network.testError()

  companion object {
    fun fitting(samples: List<NeuroLearningSets.Sample>, label: String = "Custom") =
      ArchitectureSearchData(
        samples,
        emptyList(),
        ArchitectureEvaluation.TRAINING_FIT,
        label,
        0,
        0.0,
      )

    fun split(
      samples: List<NeuroLearningSets.Sample>,
      validationFraction: Double = 0.2,
      seed: Long = 42,
      label: String = "Custom",
    ): ArchitectureSearchData {
      require(
        validationFraction.isFinite() && validationFraction > 0.0 && validationFraction < 1.0,
      ) {
        "Validation fraction must be strictly between 0 and 1."
      }
      val groups = samples.groupBy { coordinate(it) }.values.toList()
      require(groups.size >= 10) {
        "Validation requires at least 10 distinct input points. Use Training fit for truth tables or tiny datasets."
      }
      val strata =
        groups.indices.groupBy { index ->
          if (groups[index].map { it.target }.average() >= 0.5) 1 else 0
        }
      val random = SplittableRandom(seed)
      val heldOut = HashSet<Pair<Double, Double>>()
      for (indices in strata.values) {
        require(indices.size >= 2) {
          "Each class needs at least two distinct input points for validation."
        }
        val shuffled = indices.toMutableList()
        for (index in shuffled.lastIndex downTo 1) {
          val other = random.nextInt(index + 1)
          val value = shuffled[index]
          shuffled[index] = shuffled[other]
          shuffled[other] = value
        }
        val count = (shuffled.size * validationFraction).roundToInt().coerceIn(1, shuffled.size - 1)
        for (index in shuffled.take(count)) heldOut += coordinate(groups[index].first())
      }
      return ArchitectureSearchData(
        samples.filter { coordinate(it) !in heldOut },
        samples.filter { coordinate(it) in heldOut },
        ArchitectureEvaluation.VALIDATION,
        label,
        seed,
        validationFraction,
      )
    }

    private fun coordinate(sample: NeuroLearningSets.Sample): Pair<Double, Double> =
      (if (sample.x == 0.0) 0.0 else sample.x) to (if (sample.y == 0.0) 0.0 else sample.y)
  }
}

internal data class ArchitectureCheckpoint(
  val epoch: Int,
  val trainingRmse: Double,
  val score: Double,
)

internal data class ArchitectureTrialTimings(
  val openNanos: Long,
  val trainingNanos: Long,
  val scoringNanos: Long,
  val snapshotNanos: Long,
  val closeNanos: Long,
)

internal data class ArchitectureBatchSegment(
  val startEpoch: Int,
  val endEpoch: Int,
  val paddedTopology: List<Int>,
  val capacity: Int,
  val lane: Int,
)

internal class ArchitectureTrial(
  val seed: Long,
  val state: ArchitectureTrialState,
  val epochs: Int,
  val bestEpoch: Int,
  val bestRmse: Double,
  val trainingRmseAtBest: Double,
  val finalRmse: Double,
  val sampleUpdates: Long,
  val elapsedNanos: Long,
  history: List<ArchitectureCheckpoint>,
  val snapshot: NeuroXorDiagnostics.Snapshot?,
  val failure: String = "",
  val deviceInfo: TrainingDeviceInfo? = null,
  val logId: String = NeuroLog.id("trial"),
  val cohort: Boolean = false,
  val execution: ArchitectureExecution = ArchitectureExecution.REFERENCE,
  val route: ArchitectureTrialRoute =
    if (cohort) ArchitectureTrialRoute.COHORT else ArchitectureTrialRoute.SESSION,
  val timings: ArchitectureTrialTimings? = null,
  batchSegments: List<ArchitectureBatchSegment> = emptyList(),
) {
  val history: List<ArchitectureCheckpoint> = java.util.List.copyOf(history)
  val batchSegments: List<ArchitectureBatchSegment> =
    java.util.List.copyOf(
      batchSegments.map {
        it.copy(paddedTopology = java.util.List.copyOf(it.paddedTopology))
      },
    )
}

internal class ArchitectureCandidate(
  val architecture: NetworkArchitecture,
  trials: List<ArchitectureTrial>,
  val expectedSeeds: Int,
  val targetRmse: Double,
) {
  val trials: List<ArchitectureTrial> = java.util.List.copyOf(trials)
  val fullyEvaluated: Boolean =
    trials.size == expectedSeeds &&
      trials.none {
        it.state == ArchitectureTrialState.CANCELLED || it.state == ArchitectureTrialState.PRUNED
      }
  val valid: Boolean =
    fullyEvaluated &&
      trials.all { it.state == ArchitectureTrialState.COMPLETED && it.bestRmse.isFinite() }
  val successes: Int = trials.count {
    it.state == ArchitectureTrialState.COMPLETED && it.bestRmse <= targetRmse
  }
  private val errors =
    trials
      .map {
        if (it.state == ArchitectureTrialState.COMPLETED) it.bestRmse else Double.POSITIVE_INFINITY
      }
      .sorted()
  val observedMedianRmse: Double =
    if (errors.isEmpty()) Double.POSITIVE_INFINITY else median(errors)
  val medianRmse: Double = if (!valid) Double.POSITIVE_INFINITY else observedMedianRmse
  val bestRmse: Double = errors.firstOrNull() ?: Double.POSITIVE_INFINITY
  val worstRmse: Double = errors.lastOrNull() ?: Double.POSITIVE_INFINITY
  val representative: ArchitectureTrial? =
    if (!valid) null
    else
      trials.minWithOrNull(
        compareBy<ArchitectureTrial> { abs(it.bestRmse - medianRmse) }
          .thenBy { it.bestRmse }
          .thenBy { it.seed },
      )

  fun meetsTarget(required: Int): Boolean =
    valid && medianRmse <= targetRmse && successes >= required

  companion object {
    private fun median(values: List<Double>): Double =
      if (values.size % 2 == 1) values[values.size / 2]
      else values[values.size / 2 - 1] / 2.0 + values[values.size / 2] / 2.0
  }
}

internal data class ArchitectureSelection(
  val recommended: ArchitectureCandidate?,
  val bestError: ArchitectureCandidate?,
  val smallestMeetingTarget: ArchitectureCandidate?,
  val paretoFrontier: List<ArchitectureCandidate>,
  val reliableFrontier: List<ArchitectureCandidate>,
)

internal object ArchitectureRanking {
  fun select(
    candidates: List<ArchitectureCandidate>,
    config: ArchitectureSearchConfig,
    policy: ArchitecturePolicy = config.policy,
  ): ArchitectureSelection {
    val valid = candidates.filter { it.valid }
    val bySize =
      compareBy<ArchitectureCandidate> { it.architecture.parameters }
        .thenBy { it.medianRmse }
        .thenComparator { a, b ->
          ArchitectureSearchConfig.ARCHITECTURE_ORDER.compare(a.architecture, b.architecture)
        }
    val byError = compareBy<ArchitectureCandidate> { it.medianRmse }.then(bySize)
    val best = valid.minWithOrNull(byError)
    val reliable = valid.filter { it.meetsTarget(config.requiredSuccesses) }
    val smallest = reliable.minWithOrNull(bySize)
    val recommended =
      when (policy) {
        ArchitecturePolicy.SMALLEST_MEETING_TARGET -> smallest
        ArchitecturePolicy.LOWEST_RMSE -> best
        ArchitecturePolicy.SMALLEST_NEAR_BEST ->
          best?.let { winner ->
            valid
              .filter { it.medianRmse <= winner.medianRmse + config.nearBestTolerance }
              .minWithOrNull(bySize)
          }
      }
    return ArchitectureSelection(recommended, best, smallest, frontier(valid), frontier(reliable))
  }

  fun frontier(candidates: List<ArchitectureCandidate>): List<ArchitectureCandidate> {
    val sorted =
      candidates
        .filter { it.valid }
        .sortedWith(
          compareBy<ArchitectureCandidate> { it.architecture.parameters }
            .thenBy { it.medianRmse }
            .thenBy { it.architecture.toString() },
        )
    val frontier = ArrayList<ArchitectureCandidate>()
    var bestError = Double.POSITIVE_INFINITY
    for (group in sorted.groupBy { it.architecture.parameters }.values) {
      val error = group.first().medianRmse
      if (error < bestError) frontier.addAll(group.takeWhile { it.medianRmse == error })
      bestError = minOf(bestError, error)
    }
    return java.util.List.copyOf(frontier)
  }
}

internal data class ArchitectureRunningTrial(
  val architecture: NetworkArchitecture,
  val seed: Long,
  val epoch: Int,
  val bestRmse: Double,
)

internal class ArchitectureSearchProgress(
  val generated: Int,
  val plannedTrials: Int,
  val finishedTrials: Int,
  candidates: List<ArchitectureCandidate>,
  running: List<ArchitectureRunningTrial>,
  val elapsedNanos: Long,
  lineage: List<ArchitectureProposal> = emptyList(),
  val peakParallelTrials: Int = 0,
  val activeWorkers: Int = 0,
  val peakWorkers: Int = 0,
  val residentModels: Int = running.size,
  val queuedGpuRequests: Int = 0,
  val gpuBatches: Long = 0,
  val nativeTrainingCalls: Long = 0,
  val modelsPerBatch: Int = 0,
  val aggregateEpochsPerSecond: Double = 0.0,
) {
  val lineage: List<ArchitectureProposal> = java.util.List.copyOf(lineage)
  val candidates: List<ArchitectureCandidate> = java.util.List.copyOf(candidates)
  val running: List<ArchitectureRunningTrial> = java.util.List.copyOf(running)
  val fullyEvaluated: Int
    get() = candidates.count { it.fullyEvaluated }
}

internal class ArchitectureSearchResult(
  val data: ArchitectureSearchData,
  val config: ArchitectureSearchConfig,
  val termination: ArchitectureTermination,
  val generated: Int,
  candidates: List<ArchitectureCandidate>,
  val elapsedNanos: Long,
  lineage: List<ArchitectureProposal> = emptyList(),
  val peakParallelTrials: Int = 0,
  val peakWorkers: Int = 0,
  val peakResidentModels: Int = peakParallelTrials,
  val gpuBatches: Long = 0,
  val nativeTrainingCalls: Long = 0,
  val modelsPerBatch: Int = 0,
  val aggregateEpochsPerSecond: Double = 0.0,
) {
  val lineage: List<ArchitectureProposal> = java.util.List.copyOf(lineage)
  val candidates: List<ArchitectureCandidate> = java.util.List.copyOf(candidates)
  val evaluated: Int
    get() = candidates.count { it.fullyEvaluated }

  val untested: Int
    get() = generated - candidates.size

  val partial: Int
    get() = candidates.count { !it.fullyEvaluated }

  val numericalFailures: Int
    get() = candidates.sumOf { candidate ->
      candidate.trials.count { it.state == ArchitectureTrialState.FAILED }
    }

  val selection: ArchitectureSelection = ArchitectureRanking.select(this.candidates, config)
  internal var logId: String? = null
  val environment: String =
    "Kotlin ${KotlinVersion.CURRENT}; JVM ${System.getProperty("java.version")}; ${System.getProperty("os.name")}/${System.getProperty("os.arch")}"
}

internal fun interface ArchitectureSearcher {
  fun search(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    onProgress: (ArchitectureSearchProgress) -> Unit,
    cancelled: () -> Boolean,
  ): ArchitectureSearchResult
}

internal class NeuroArchitectureSearch(
  private val openSession:
    ((
      Neuro,
      TrainingBackend,
      Neuro.TrainingPrecision,
      Int,
      TrainingEngine,
    ) -> NeuroTrainingSession)? =
    null,
  private val openTensorFlowService: (Neuro.TrainingPrecision, Int) -> TensorFlowSearchService =
    { precision, batch ->
      TensorFlowSearchService(precision, batch)
    },
) : ArchitectureSearcher {
  constructor(
    openSession:
      (
        Neuro,
        TrainingBackend,
        Neuro.TrainingPrecision,
        Int,
        TrainingEngine,
      ) -> NeuroTrainingSession,
  ) : this(openSession, { precision, batch -> TensorFlowSearchService(precision, batch) })

  override fun search(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    onProgress: (ArchitectureSearchProgress) -> Unit,
    cancelled: () -> Boolean,
  ): ArchitectureSearchResult = executeSearch(data, config, onProgress, cancelled, null)

  internal fun searchManifest(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    architectures: List<NetworkArchitecture>,
    onProgress: (ArchitectureSearchProgress) -> Unit = {},
    cancelled: () -> Boolean = { false },
  ): ArchitectureSearchResult {
    require(config.strategy == ArchitectureSearchStrategy.EXHAUSTIVE) {
      "A frozen manifest requires EXHAUSTIVE scheduling."
    }
    val manifest = java.util.List.copyOf(architectures)
    require(manifest.isNotEmpty() && manifest.distinct().size == manifest.size) {
      "Manifest architectures must be nonempty and distinct."
    }
    require(manifest.all(config::acceptsArchitecture)) {
      "Manifest contains an architecture outside the configured domain."
    }
    require(
      manifest.take(config.maxTrials / config.seeds.size).sumOf { it.parameters.toLong() } *
        config.seeds.size <= 8_000_000L,
    ) {
      "Manifest checkpoint storage exceeds 8 million parameters."
    }
    return executeSearch(data, config, onProgress, cancelled, manifest)
  }

  private fun executeSearch(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    onProgress: (ArchitectureSearchProgress) -> Unit,
    cancelled: () -> Boolean,
    manifest: List<NetworkArchitecture>?,
  ): ArchitectureSearchResult {
    val searchId = NeuroLog.id("search")
    NeuroLog.info(
      "search",
      "search.started",
      "searchId" to searchId,
      "strategy" to config.strategy,
      "backend" to config.backend,
      "precision" to config.precision,
      "batchSize" to config.batchSize,
      "engine" to config.engine,
      "execution" to config.execution,
      "sigmoid" to config.hyperParameters.sigmoidMode,
      "budgetPolicy" to config.budgetPolicy,
      "modelsPerBatch" to config.modelsPerBatch,
      "initialEpochs" to config.initialEpochs,
      "reductionFactor" to config.reductionFactor,
      "trainingSamples" to data.training.size,
      "validationSamples" to data.validation.size,
      "datasetFingerprint" to data.fingerprint,
      "searchSeed" to config.searchSeed,
      "parallelism" to config.parallelism,
      "maxTrials" to config.maxTrials,
      "maxEpochs" to config.maxEpochs,
    )
    try {
      val report =
        if (config.execution == ArchitectureExecution.BATCHED) {
          BatchedPopulationSearch(data, config, manifest, searchId = searchId)
            .search(onProgress, cancelled)
        } else
          NeuroTrainingDeviceService(config.parallelism).use { service ->
            val sessionFactory = openSession ?: service::openSession
            fun run(queue: TensorFlowSearchService?): ArchitectureSearchResult {
              val async: AsyncArchitectureEvaluator? = queue?.let { device ->
                { architecture, seed, stop, progress, executor ->
                  OptimizedArchitectureTrial(
                      data,
                      config,
                      architecture,
                      seed,
                      stop,
                      progress,
                      searchId,
                    )
                    .evaluateAsync(device, executor)
                }
              }
              val activity = {
                queue?.let {
                  ArchitectureDeviceActivity(
                    it.residentModels,
                    it.peakResidentModels,
                    it.queuedRequests,
                    it.batchesLaunched,
                  )
                } ?: ArchitectureDeviceActivity()
              }
              return if (config.strategy == ArchitectureSearchStrategy.ADAPTIVE)
                searchAdaptive(
                  data,
                  config,
                  onProgress,
                  cancelled,
                  searchId,
                  sessionFactory,
                  service::openCohort,
                  async,
                  activity,
                )
              else
                searchExhaustive(
                  data,
                  config,
                  onProgress,
                  cancelled,
                  searchId,
                  sessionFactory,
                  service::openCohort,
                  async,
                  activity,
                  manifest,
                )
            }
            if (config.usesTensorFlowQueue)
              openTensorFlowService(config.precision, config.batchSize).use(::run)
            else run(null)
          }
      report.logId = searchId
      NeuroLog.info(
        "search",
        "search.completed",
        "searchId" to searchId,
        "termination" to report.termination,
        "generated" to report.generated,
        "evaluated" to report.evaluated,
        "partial" to report.partial,
        "failedTrials" to report.numericalFailures,
        "peakParallelTrials" to report.peakParallelTrials,
        "nativeTrainingCalls" to report.nativeTrainingCalls,
        "modelsPerBatch" to report.modelsPerBatch,
        "aggregateEpochsPerSecond" to report.aggregateEpochsPerSecond,
        "elapsedMs" to report.elapsedNanos / 1_000_000,
        "recommended" to report.selection.recommended?.architecture,
      )
      return report
    } catch (exception: Exception) {
      NeuroLog.error("search", "search.failed", exception, "searchId" to searchId)
      throw exception
    }
  }

  private fun searchExhaustive(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    onProgress: (ArchitectureSearchProgress) -> Unit,
    cancelled: () -> Boolean,
    searchId: String,
    sessionFactory:
      (
        Neuro,
        TrainingBackend,
        Neuro.TrainingPrecision,
        Int,
        TrainingEngine,
      ) -> NeuroTrainingSession,
    cohortFactory:
      (List<Neuro>, TrainingBackend, Neuro.TrainingPrecision, Int, Int) -> NeuroTrainingCohort,
    evaluateAsync: AsyncArchitectureEvaluator?,
    deviceActivity: () -> ArchitectureDeviceActivity,
    manifest: List<NetworkArchitecture>?,
  ): ArchitectureSearchResult {
    val architectures = manifest ?: config.architectures()
    val planned = architectures.take(config.maxTrials / config.seeds.size)
    val requests = planned.flatMap { architecture -> config.seeds.map { architecture to it } }
    val start = System.nanoTime()
    val stopping = AtomicBoolean(false)
    val group:
      ((NetworkArchitecture, List<Long>, () -> Boolean, (Int, Int, Double) -> Unit) -> List<
          ArchitectureTrial,
        >)? =
      if (
        config.engine == TrainingEngine.SMALL && config.execution == ArchitectureExecution.REFERENCE
      )
        { architecture, seeds, stop, progress ->
          evaluateArchitectureCohort(
            data,
            config,
            architecture,
            seeds,
            stop,
            progress,
            searchId,
            cohortFactory,
          )
        }
      else null
    val dispatcher =
      ArchitectureTrialDispatcher(
        config.parallelism,
        { architecture, seed, stop, progress ->
          evaluate(data, config, architecture, seed, stop, progress, searchId, sessionFactory)
        },
        group,
        evaluateAsync,
      )
    val activity = dispatcher.activity
    val trials = LinkedHashMap<NetworkArchitecture, MutableMap<Long, ArchitectureTrial>>()
    var submitted = 0
    var received = 0
    var lastPublish = Long.MIN_VALUE
    var termination: ArchitectureTermination? = null
    var candidateCache: List<ArchitectureCandidate>? = null
    fun candidates(): List<ArchitectureCandidate> =
      candidateCache
        ?: java.util.List.copyOf(
            trials.entries
              .map { (architecture, values) ->
                ArchitectureCandidate(
                  architecture,
                  config.seeds.mapNotNull { values[it] },
                  config.seeds.size,
                  config.targetRmse,
                )
              }
              .sortedWith { a, b ->
                ArchitectureSearchConfig.ARCHITECTURE_ORDER.compare(a.architecture, b.architecture)
              },
          )
          .also { candidateCache = it }
    fun publish(force: Boolean = false) {
      val now = System.nanoTime()
      if (force || lastPublish == Long.MIN_VALUE || now - lastPublish >= 100_000_000L) {
        val device = deviceActivity()
        val active = activity.snapshot()
        onProgress(
          ArchitectureSearchProgress(
            architectures.size,
            requests.size,
            received,
            candidates(),
            active,
            now - start,
            peakParallelTrials = activity.peak,
            activeWorkers = dispatcher.activeWorkers,
            peakWorkers = dispatcher.peakWorkers,
            residentModels = if (config.usesTensorFlowQueue) device.residentModels else active.size,
            queuedGpuRequests = device.queuedRequests,
            gpuBatches = device.batches,
          ),
        )
        lastPublish = now
      }
    }
    fun checkStop() {
      if (termination != null) return
      if (cancelled() || Thread.currentThread().isInterrupted)
        termination = ArchitectureTermination.CANCELLED
      else if (
        config.timeLimitSeconds > 0 &&
          (System.nanoTime() - start) / 1_000_000_000L >= config.timeLimitSeconds
      ) {
        termination = ArchitectureTermination.TIME_LIMIT
      }
      if (termination != null) stopping.set(true)
    }
    var searchFailure: Throwable? = null
    try {
      publish(true)
      while (received < submitted || submitted < requests.size && termination == null) {
        checkStop()
        while (
          termination == null &&
            submitted < requests.size &&
            submitted - received < config.concurrentModels
        ) {
          val index = submitted
          val (architecture, seed) = requests[index]
          val seeds = arrayListOf(seed)
          val available = config.concurrentModels - (submitted - received)
          while (
            group != null &&
              seeds.size < available &&
              requests.getOrNull(index + seeds.size)?.first == architecture
          ) {
            seeds += requests[index + seeds.size].second
          }
          submitted += seeds.size
          dispatcher.submit(index, architecture, seeds) {
            stopping.get() || Thread.currentThread().isInterrupted
          }
        }
        if (received < submitted) {
          val completed = dispatcher.poll(50)
          if (completed != null) {
            completed.forEach { finished ->
              trials.getOrPut(finished.architecture) { LinkedHashMap() }[finished.trial.seed] =
                finished.trial
              received++
              candidateCache = null
            }
          }
        }
        publish()
      }
      checkStop()
      val end =
        termination
          ?: if (planned.size < architectures.size) ArchitectureTermination.TRIAL_BUDGET
          else ArchitectureTermination.COMPLETED
      publish(true)
      val device = deviceActivity()
      return ArchitectureSearchResult(
        data,
        config,
        end,
        architectures.size,
        candidates(),
        System.nanoTime() - start,
        peakParallelTrials = activity.peak,
        peakWorkers = dispatcher.peakWorkers,
        peakResidentModels =
          if (config.usesTensorFlowQueue) device.peakResidentModels else activity.peak,
        gpuBatches = device.batches,
      )
    } catch (failure: Throwable) {
      searchFailure = failure
      throw failure
    } finally {
      stopping.set(true)
      try {
        dispatcher.close()
      } catch (cleanup: Throwable) {
        if (searchFailure == null) throw cleanup else searchFailure.addSuppressed(cleanup)
      }
    }
  }

  private fun searchAdaptive(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    onProgress: (ArchitectureSearchProgress) -> Unit,
    cancelled: () -> Boolean,
    searchId: String,
    sessionFactory:
      (
        Neuro,
        TrainingBackend,
        Neuro.TrainingPrecision,
        Int,
        TrainingEngine,
      ) -> NeuroTrainingSession,
    cohortFactory:
      (List<Neuro>, TrainingBackend, Neuro.TrainingPrecision, Int, Int) -> NeuroTrainingCohort,
    evaluateAsync: AsyncArchitectureEvaluator?,
    deviceActivity: () -> ArchitectureDeviceActivity,
  ): ArchitectureSearchResult =
    AdaptiveTrialScheduler(
        data,
        config,
        searchId,
        evaluateGroup =
          if (
            config.engine == TrainingEngine.SMALL &&
              config.execution == ArchitectureExecution.REFERENCE
          )
            { architecture, seeds, stop, progress ->
              evaluateArchitectureCohort(
                data,
                config,
                architecture,
                seeds,
                stop,
                progress,
                searchId,
                cohortFactory,
              )
            }
          else null,
        evaluateAsync = evaluateAsync,
        deviceActivity = deviceActivity,
      ) { architecture, seed, stop, progress ->
        evaluate(data, config, architecture, seed, stop, progress, searchId, sessionFactory)
      }
      .search(onProgress, cancelled)

  fun search(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
  ): ArchitectureSearchResult = search(data, config, {}, { false })

  internal fun evaluate(
    data: ArchitectureSearchData,
    config: ArchitectureSearchConfig,
    architecture: NetworkArchitecture,
    seed: Long,
    cancelled: () -> Boolean,
    progress: (Int, Double) -> Unit,
    searchId: String? = null,
    sessionFactory:
      ((
        Neuro,
        TrainingBackend,
        Neuro.TrainingPrecision,
        Int,
        TrainingEngine,
      ) -> NeuroTrainingSession)? =
      openSession,
  ): ArchitectureTrial {
    if (config.execution == ArchitectureExecution.OPTIMIZED)
      return OptimizedArchitectureTrial(
          data,
          config,
          architecture,
          seed,
          cancelled,
          progress,
          searchId,
        )
        .evaluate(
          sessionFactory
            ?: { model, backend, precision, batch, engine ->
              model.newTrainingSession(backend, precision, batch, engine)
            },
        )
    val trialId = NeuroLog.id("trial")
    NeuroLog.info(
      "search",
      "search.trial.started",
      "searchId" to searchId,
      "trialId" to trialId,
      "topology" to architecture,
      "seed" to seed,
      "requestedBackend" to config.backend,
      "requestedPrecision" to config.precision,
      "batchSize" to config.batchSize,
    )
    val start = System.nanoTime()
    val history = ArrayList<ArchitectureCheckpoint>()
    var epoch = 0
    var bestEpoch = 0
    var best = Double.POSITIVE_INFINITY
    var trainingAtBest = Double.POSITIVE_INFINITY
    var finalScore = Double.POSITIVE_INFINITY
    var bestSnapshot: NeuroXorDiagnostics.Snapshot? = null
    var deviceInfo: TrainingDeviceInfo? = null
    var evaluatedModel: Neuro? = null
    var openNanos = 0L
    var trainingNanos = 0L
    var scoringNanos = 0L
    var snapshotNanos = 0L
    var closeNanos = 0L
    fun result(state: ArchitectureTrialState, message: String = "") =
      ArchitectureTrial(
        seed,
        state,
        epoch,
        bestEpoch,
        best,
        trainingAtBest,
        finalScore,
        epoch.toLong() * data.training.size,
        System.nanoTime() - start,
        history,
        bestSnapshot,
        message,
        deviceInfo,
        trialId,
        timings =
          if (deviceInfo == null) null
          else
            ArchitectureTrialTimings(
              openNanos,
              trainingNanos,
              scoringNanos,
              snapshotNanos,
              closeNanos,
            ),
      )
    fun finished(trial: ArchitectureTrial): ArchitectureTrial = trial.also {
      NeuroLog.info(
        "search",
        "search.trial.finished",
        "searchId" to searchId,
        "trialId" to trialId,
        "state" to trial.state,
        "epochs" to epoch,
        "bestEpoch" to bestEpoch,
        "bestRmse" to best,
        "elapsedMs" to trial.elapsedNanos / 1_000_000,
      )
    }
    if (cancelled()) return finished(result(ArchitectureTrialState.CANCELLED))
    val trial =
      try {
        val openStarted = System.nanoTime()
        val model =
          data.newNetwork(architecture, config.hyperParameters, seed).also { evaluatedModel = it }
        fun checkPoint() {
          val scoringStarted = System.nanoTime()
          val training = model.trainingError()
          finalScore =
            if (data.evaluation == ArchitectureEvaluation.TRAINING_FIT) training
            else data.score(model)
          scoringNanos += System.nanoTime() - scoringStarted
          check(training.isFinite() && finalScore.isFinite()) {
            "Training produced a non-finite RMSE."
          }
          if (finalScore < best) {
            best = finalScore
            bestEpoch = epoch
            trainingAtBest = training
            val snapshotStarted = System.nanoTime()
            bestSnapshot = NeuroXorDiagnostics.capture(model, epoch, training)
            snapshotNanos += System.nanoTime() - snapshotStarted
          }
          history += ArchitectureCheckpoint(epoch, training, finalScore)
          if (history.size > 128) {
            val retained = history.filterIndexed { index, point ->
              index == 0 || index % 2 == 0 || index == history.lastIndex || point.epoch == bestEpoch
            }
            history.clear()
            history.addAll(retained)
          }
          NeuroLog.debug("search", "search.trial.checkpoint") {
            mapOf(
              "searchId" to searchId,
              "trialId" to trialId,
              "epoch" to epoch,
              "trainingRmse" to training,
              "score" to finalScore,
              "bestRmse" to best,
            )
          }
          progress(epoch, best)
        }
        val actualSession =
          sessionFactory?.invoke(
            model,
            config.backend,
            config.precision,
            config.batchSize,
            config.engine,
          )
            ?: model.newTrainingSession(
              config.backend,
              config.precision,
              config.batchSize,
              config.engine,
            )
        openNanos = System.nanoTime() - openStarted
        val trainingSession =
          object : NeuroTrainingSession by actualSession {
            override fun close() {
              val closing = System.nanoTime()
              try {
                actualSession.close()
              } finally {
                closeNanos += System.nanoTime() - closing
              }
            }
          }
        val state = trainingSession.use { session ->
          deviceInfo = session.info
          NeuroLog.info(
            "search",
            "search.trial.backend.ready",
            "searchId" to searchId,
            "trialId" to trialId,
            "model" to model.logId,
            "session" to model.trainingSessionLogId,
            "effectiveBackend" to session.info.backend,
            "effectivePrecision" to session.info.precision,
            "engine" to session.info.engine,
            "simdBits" to session.info.simdBits,
            "sigmoid" to session.info.sigmoid,
            "device" to session.info.name,
            "deviceIdentity" to session.info.identity,
            "kernelVersion" to session.info.kernelVersion,
          )
          checkPoint()
          val trainingStarted = System.nanoTime()
          val previousScoring = scoringNanos
          val previousSnapshots = snapshotNanos
          try {
            while (epoch < config.maxEpochs) {
              if (cancelled()) return@use ArchitectureTrialState.CANCELLED
              if (config.engine == TrainingEngine.SMALL) {
                val boundary =
                  minOf(config.maxEpochs - epoch, config.checkEvery - epoch % config.checkEvery)
                val chunk =
                  session.trainChunk(
                    TrainingChunkRequest(boundary, checkEvery = boundary, cancelled = cancelled),
                  )
                check(chunk.committedEpochs in 0..boundary) {
                  "Training chunk crossed a search scoring boundary."
                }
                epoch += chunk.committedEpochs
                check(chunk.rmse.isFinite()) { "Training produced a non-finite RMSE." }
                if (chunk.termination == TrainingTermination.CANCELLED)
                  return@use ArchitectureTrialState.CANCELLED
              } else {
                val training = trainConfiguredEpoch(model, session, config.batchSize)
                epoch++
                check(training.isFinite()) { "Training produced a non-finite RMSE." }
              }
              if (epoch % config.checkEvery == 0 || epoch == config.maxEpochs) checkPoint()
            }
            ArchitectureTrialState.COMPLETED
          } finally {
            trainingNanos =
              maxOf(
                0L,
                System.nanoTime() -
                  trainingStarted -
                  (scoringNanos - previousScoring) -
                  (snapshotNanos - previousSnapshots),
              )
          }
        }
        result(state)
      } catch (exception: Exception) {
        if (exception is InterruptedException)
          NeuroLog.warn(
            "search",
            "search.trial.interrupted",
            exception,
            "searchId" to searchId,
            "trialId" to trialId,
            "epoch" to epoch,
          )
        else
          NeuroLog.error(
            "search",
            "search.trial.failed",
            exception,
            "searchId" to searchId,
            "trialId" to trialId,
            "epoch" to epoch,
          )
        // Count committed work even when cleanup throws after publishing the latest epoch.
        // Retain the last scored checkpoint; failed trials must remain disqualified.
        epoch = evaluatedModel?.statistics()?.epochsTrained?.toInt() ?: epoch
        if (exception is InterruptedException) {
          Thread.currentThread().interrupt()
          result(ArchitectureTrialState.CANCELLED)
        } else
          result(ArchitectureTrialState.FAILED, exception.message ?: exception.javaClass.simpleName)
      }
    return finished(trial)
  }
}

internal class ArchitectureSearchSession {
  class Token internal constructor(val id: Long) {
    val cancelled = AtomicBoolean(false)
  }

  private var next = 0L
  @Volatile private var active: Token? = null

  @Synchronized
  fun begin(): Token {
    active?.cancelled?.set(true)
    return Token(++next).also {
      active = it
      NeuroLog.debug("search", "search.token.started") { mapOf("token" to it.id) }
    }
  }

  fun cancel() {
    active?.let {
      if (it.cancelled.compareAndSet(false, true))
        NeuroLog.info("search", "search.cancellation.requested", "token" to it.id)
    }
  }

  @Synchronized
  fun invalidate() {
    cancel()
    active = null
  }

  fun isCurrent(token: Token): Boolean = active === token
}
