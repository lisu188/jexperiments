package com.lis.neuro

import org.tensorflow.ConcreteFunction
import org.tensorflow.Graph
import org.tensorflow.Session
import org.tensorflow.Signature
import org.tensorflow.Tensor
import org.tensorflow.TensorFlow
import org.tensorflow.ndarray.Shape
import org.tensorflow.ndarray.buffer.DataBuffers
import org.tensorflow.proto.AttrValue
import org.tensorflow.proto.ConfigProto
import org.tensorflow.proto.DataType
import org.tensorflow.proto.FunctionDef
import org.tensorflow.proto.GPUOptions
import org.tensorflow.proto.GraphDef
import org.tensorflow.proto.NameAttrList
import org.tensorflow.proto.NodeDef
import org.tensorflow.proto.TensorProto
import org.tensorflow.proto.TensorShapeProto
import org.tensorflow.types.TFloat32
import org.tensorflow.types.TFloat64
import org.tensorflow.types.TInt32

/**
 * The only numerical implementation. Kotlin owns data, ordering and publication, TensorFlow owns
 * math.
 */
internal object TensorFlowMath {
  private data class Key(
    val topology: List<Int>,
    val beta: Double,
    val sigmoid: Neuro.SigmoidMode,
    val precision: Neuro.TrainingPrecision,
    val device: String,
  )

  private class Cached(val graph: NetworkGraph) {
    var users = 0
  }

  private val cache = LinkedHashMap<Key, Cached>(8, 0.75f, true)
  private val primitives by lazy { PrimitiveGraph() }
  private val gpuProbe: Result<Unit> by lazy {
    runCatching {
      val graph = Definition(Neuro.TrainingPrecision.FP32, GPU)
      val input = graph.placeholder("input", longArrayOf(1, 1))
      val output = graph.matmul(input, input)
      graph.open().use { runtime ->
        TFloat32.tensorOf(Shape.of(1, 1), DataBuffers.of(2.0f)).use { value ->
          runtime.session.runner().feed(input, value).fetch(output).run().use { result ->
            check((result[0] as TFloat32).getFloat(0, 0) == 4.0f)
          }
        }
      }
    }
  }
  private const val CPU = "/device:CPU:0"
  private const val GPU = "/device:GPU:0"

  fun isGpuAvailable(): Boolean = gpuProbe.isSuccess

  fun gpuFailure(): String = gpuProbe.exceptionOrNull()?.message ?: ""

  fun info(
    backend: TrainingBackend,
    precision: Neuro.TrainingPrecision,
    engine: TrainingEngine = TrainingEngine.REFERENCE,
    sigmoid: Neuro.SigmoidMode = Neuro.SigmoidMode.EXACT,
  ): TrainingDeviceInfo {
    val device = device(backend)
    return TrainingDeviceInfo(
      if (device == CPU) TrainingBackend.CPU else TrainingBackend.GPU,
      "TensorFlow ${TensorFlow.version()} ${if (device == CPU) "CPU" else "GPU 0"}",
      "tensorflow:$device",
      precision.name,
      "tensorflow-${TensorFlow.version()}-dense-loop-v2",
      engine,
      0,
      sigmoid.name,
    )
  }

  internal fun device(backend: TrainingBackend): String {
    if (backend == TrainingBackend.CPU || backend == TrainingBackend.AUTO) return CPU
    check(isGpuAvailable()) {
      "TensorFlow GPU unavailable: ${gpuFailure()}. Use a GPU-enabled Linux runtime or select CPU."
    }
    return GPU
  }

  fun predict(
    topology: IntArray,
    weights: Array<DoubleArray>,
    biases: Array<DoubleArray>,
    hp: Neuro.HyperParameters,
    inputs: DoubleArray,
    batchSize: Int,
    precision: Neuro.TrainingPrecision = Neuro.TrainingPrecision.FP64,
    backend: TrainingBackend = TrainingBackend.CPU,
  ): DoubleArray {
    if (batchSize == 0) return DoubleArray(0)
    return withInference(topology, hp, precision, backend) {
      it.infer(weights, biases, inputs, batchSize, false).last()
    }
  }

  fun evaluate(
    topology: IntArray,
    weights: Array<DoubleArray>,
    biases: Array<DoubleArray>,
    hp: Neuro.HyperParameters,
    inputs: DoubleArray,
    batchSize: Int,
    precision: Neuro.TrainingPrecision = Neuro.TrainingPrecision.FP64,
    backend: TrainingBackend = TrainingBackend.CPU,
  ): Array<DoubleArray> {
    if (batchSize == 0) return Array(topology.size) { DoubleArray(0) }
    return withInference(topology, hp, precision, backend) {
      it.infer(weights, biases, inputs, batchSize, true)
    }
  }

  fun error(
    topology: IntArray,
    weights: Array<DoubleArray>,
    biases: Array<DoubleArray>,
    hp: Neuro.HyperParameters,
    inputs: DoubleArray,
    targets: DoubleArray,
    precision: Neuro.TrainingPrecision = Neuro.TrainingPrecision.FP64,
    backend: TrainingBackend = TrainingBackend.CPU,
  ): Double {
    if (inputs.isEmpty()) return Double.NaN
    return withInference(topology, hp, precision, backend) {
      it.error(weights, biases, inputs, targets)
    }
  }

  fun sigmoid(value: Double, mode: Neuro.SigmoidMode): Double =
    primitives
      .run(if (mode == Neuro.SigmoidMode.EXACT) "exact" else "fast", doubleArrayOf(value))[0]

  fun contributions(inputs: DoubleArray, weights: DoubleArray): DoubleArray {
    require(inputs.size == weights.size)
    return primitives.run("product", inputs, weights)
  }

  fun sum(values: DoubleArray): Double = primitives.run("sum", values)[0]

  fun squaredNorm(values: DoubleArray): Double = primitives.run("squareSum", values)[0]

  fun norm(values: DoubleArray): Double = primitives.run("norm", values)[0]

  fun xavierLimit(inputs: Int, outputs: Int): Double =
    primitives.run("xavier", doubleArrayOf((inputs + outputs).toDouble()))[0]

  fun trainingKernel(
    state: NeuroTrainingState,
    hp: Neuro.HyperParameters,
    precision: Neuro.TrainingPrecision,
    backend: TrainingBackend,
    engine: TrainingEngine = TrainingEngine.REFERENCE,
  ): SmallTrainingKernel = TrainingGraph(state, hp, precision, backend, engine)

  fun searchCohort(
    states: Array<NeuroTrainingState>,
    hp: Neuro.HyperParameters,
    precision: Neuro.TrainingPrecision,
    backend: TrainingBackend,
    validationInputs: DoubleArray,
    validationTargets: DoubleArray,
    batchSize: Int = 1,
    paddedTopology: IntArray? = null,
    intraOpThreads: Int = 1,
  ): TensorFlowSearchCohort =
    TensorFlowCohortGraph(
      states,
      hp,
      precision,
      backend,
      validationInputs,
      validationTargets,
      batchSize,
      paddedTopology,
      intraOpThreads,
    )

  private fun <T> withInference(
    topology: IntArray,
    hp: Neuro.HyperParameters,
    precision: Neuro.TrainingPrecision,
    backend: TrainingBackend,
    operation: (NetworkGraph) -> T,
  ): T {
    val key = Key(topology.toList(), hp.beta, hp.sigmoidMode, precision, device(backend))
    val entry =
      synchronized(cache) {
        val existing = cache[key]
        if (existing != null) existing.also { it.users++ }
        else {
          if (cache.size >= 8) {
            val idle = cache.entries.firstOrNull { it.value.users == 0 }
            if (idle != null) {
              cache.remove(idle.key)
              idle.value.graph.close()
            }
          }
          Cached(NetworkGraph(topology.copyOf(), hp, precision, key.device)).also {
            it.users = 1
            if (cache.size < 8) cache[key] = it
          }
        }
      }
    try {
      return operation(entry.graph)
    } finally {
      synchronized(cache) {
        entry.users--
        if (cache[key] !== entry) entry.graph.close()
      }
    }
  }

  /** Used at application shutdown and by lifecycle tests; active calls cannot be invalidated. */
  fun clearInferenceCache() =
    synchronized(cache) {
      val idle = cache.entries.filter { it.value.users == 0 }
      idle.forEach { (key, value) ->
        cache.remove(key)
        value.graph.close()
      }
    }

  private class NetworkGraph(
    val topology: IntArray,
    hp: Neuro.HyperParameters,
    val precision: Neuro.TrainingPrecision,
    device: String,
  ) : AutoCloseable {
    private val definition = Definition(precision, device)
    private val input = definition.placeholder("input", longArrayOf(-1, topology.first().toLong()))
    private val target = definition.placeholder("target", longArrayOf(-1, topology.last().toLong()))
    private val weights =
      topology.drop(1).indices.map { layer ->
        definition.placeholder(
          "weight$layer",
          longArrayOf(topology[layer + 1].toLong(), topology[layer].toLong()),
        )
      }
    private val biases =
      topology.drop(1).indices.map { layer ->
        definition.placeholder("bias$layer", longArrayOf(topology[layer + 1].toLong()))
      }
    // TensorFlow forbids feeding and fetching the same tensor in one run.
    // An identity lets diagnostic callers fetch the input layer as well.
    private val activations =
      definition.forward(definition.op("Identity", input), weights, biases, hp)
    private val rmse = definition.rmse(activations.last(), target)
    private val runtime = definition.open()

    fun infer(
      w: Array<DoubleArray>,
      b: Array<DoubleArray>,
      inputs: DoubleArray,
      count: Int,
      intermediate: Boolean,
    ): Array<DoubleArray> =
      feed(w, b, inputs, count) { runner ->
        val fetches = if (intermediate) activations else listOf(activations.last())
        fetches.forEach { runner.fetch(it) }
        runner.run().use { result -> Array(fetches.size) { doubles(result[it]) } }
      }

    fun error(
      w: Array<DoubleArray>,
      b: Array<DoubleArray>,
      inputs: DoubleArray,
      targets: DoubleArray,
    ): Double {
      val count = inputs.size / topology.first()
      return feed(w, b, inputs, count) { runner ->
        tensor(targets, precision, count.toLong(), topology.last().toLong()).use { values ->
          runner.feed(target, values).fetch(rmse).run().use { doubles(it[0])[0] }
        }
      }
    }

    private fun <T> feed(
      w: Array<DoubleArray>,
      b: Array<DoubleArray>,
      inputs: DoubleArray,
      count: Int,
      operation: (Session.Runner) -> T,
    ): T {
      val tensors = ArrayList<Tensor>()
      try {
        val runner = runtime.session.runner()
        fun feed(name: String, values: DoubleArray, vararg shape: Long) {
          val value = tensor(values, precision, *shape)
          tensors += value
          runner.feed(name, value)
        }
        feed(
          input,
          inputs.copyOf(count * topology.first()),
          count.toLong(),
          topology.first().toLong(),
        )
        for (layer in weights.indices) {
          feed(weights[layer], w[layer], topology[layer + 1].toLong(), topology[layer].toLong())
          feed(biases[layer], b[layer], topology[layer + 1].toLong())
        }
        return operation(runner)
      } finally {
        tensors.asReversed().forEach { it.close() }
      }
    }

    override fun close() = runtime.close()
  }

  private class TrainingGraph(
    initial: NeuroTrainingState,
    hp: Neuro.HyperParameters,
    private val precision: Neuro.TrainingPrecision,
    backend: TrainingBackend,
    engine: TrainingEngine,
  ) : SmallTrainingKernel {
    override val info = info(backend, precision, engine, hp.sigmoidMode)
    private val source =
      validate(initial)
        .copy(
          topology = initial.topology.copyOf(),
          weights = Array(initial.weights.size) { initial.weights[it].copyOf() },
          biases = Array(initial.biases.size) { initial.biases[it].copyOf() },
          weightVelocity =
            Array(initial.weightVelocity.size) { initial.weightVelocity[it].copyOf() },
          biasVelocity = Array(initial.biasVelocity.size) { initial.biasVelocity[it].copyOf() },
          inputs = if (initial.sharedDataset) initial.inputs else initial.inputs.copyOf(),
          targets = if (initial.sharedDataset) initial.targets else initial.targets.copyOf(),
        )
    private val definition = Definition(precision, device(backend))
    private val topology = source.topology
    private val dataset =
      definition.placeholder("dataset", longArrayOf(-1, topology.first().toLong()))
    private val targets =
      definition.placeholder("targets", longArrayOf(-1, topology.last().toLong()))
    private val order = definition.placeholder("order", longArrayOf(-1), DataType.DT_INT32)
    private val batch = definition.placeholder("batch", longArrayOf(), DataType.DT_INT32)
    private val parameters =
      arrayOf(source.weights, source.biases, source.weightVelocity, source.biasVelocity)
    private val variables =
      Array(4) { kind ->
        Array(source.weights.size) { layer ->
          val shape =
            if (kind % 2 == 0) longArrayOf(topology[layer + 1].toLong(), topology[layer].toLong())
            else longArrayOf(topology[layer + 1].toLong())
          definition.variable("p${kind}_$layer", shape)
        }
      }
    private val runtime: RuntimeGraph
    private val inputTensor: Tensor
    private val targetTensor: Tensor
    private var closed = false
    private var failed = false

    init {
      if (precision == Neuro.TrainingPrecision.FP32) {
        require(
          (parameters.flatMap { it.toList() } +
              listOf(
                source.inputs,
                source.targets,
                doubleArrayOf(hp.learningRate, hp.momentum, hp.beta),
              ))
            .all { values -> values.all { it.toFloat().isFinite() } },
        ) {
          "Training state and hyperparameters must be representable in FP32."
        }
      }
      buildTrainingLoop(hp, backend)
      runtime = definition.open()
      var data: Tensor? = null
      var expected: Tensor? = null
      try {
        data = tensor(source.inputs, precision, source.samples.toLong(), topology.first().toLong())
        expected =
          tensor(source.targets, precision, source.samples.toLong(), topology.last().toLong())
        initialize()
        inputTensor = data
        targetTensor = expected
      } catch (failure: Throwable) {
        expected?.close()
        data?.close()
        runtime.close()
        throw failure
      }
    }

    private fun buildTrainingLoop(hp: Neuro.HyperParameters, backend: TrainingBackend) {
      // All parameters are loop values: an update can only read the preceding batch's complete
      // state.
      val parameterShapes =
        variables.indices.flatMap { kind ->
          variables[kind].indices.map { layer ->
            if (kind % 2 == 0) longArrayOf(topology[layer + 1].toLong(), topology[layer].toLong())
            else longArrayOf(topology[layer + 1].toLong())
          }
        }
      val shapes =
        listOf(
          longArrayOf(),
          longArrayOf(),
          longArrayOf(-1, topology.first().toLong()),
          longArrayOf(-1, topology.last().toLong()),
          longArrayOf(-1),
        ) + parameterShapes
      val types =
        listOf(
          DataType.DT_INT32,
          DataType.DT_INT32,
          definition.dtype,
          definition.dtype,
          DataType.DT_INT32,
        ) + List(parameterShapes.size) { definition.dtype }
      fun arguments(graph: Definition) =
        shapes.indices.map { graph.placeholder("arg$it", shapes[it], types[it]) }
      val condition = Definition(precision, device(backend))
      val conditionArgs = arguments(condition)
      val conditionOutput =
        condition.intOp("Less", conditionArgs[0], condition.size(conditionArgs[4]))
      val cond = condition.function("training_condition", conditionArgs, listOf(conditionOutput))

      val body = Definition(precision, device(backend))
      val args = arguments(body)
      val position = args[0]
      // Flattening the requested permutations must never combine the tail of one epoch with the
      // next.
      val samples = body.intScalar(maxOf(1, source.samples))
      val count =
        body.intOp(
          "Minimum",
          args[1],
          body.intOp("Sub", samples, body.intOp("FloorMod", position, samples)),
        )
      val rows =
        body.node(
          "Slice",
          listOf(args[4], body.intVector(position), body.intVector(count)),
          mapOf(
            "T" to Definition.type(DataType.DT_INT32),
            "Index" to Definition.type(DataType.DT_INT32),
          ),
        )
      val input = body.gather(args[2], rows)
      val target = body.gather(args[3], rows)
      val layers = source.weights.size
      val previous = Array(4) { kind -> List(layers) { layer -> args[5 + kind * layers + layer] } }
      val next = batchUpdate(body, hp, previous, input, target, body.cast(count, definition.dtype))
      val outputs =
        listOf(body.intOp("AddV2", position, count)) +
          args.subList(1, 5) +
          next.flatMap { it.toList() }
      val step = body.function("training_batch", args, outputs)
      definition.function(cond)
      definition.function(step)
      val initial =
        listOf(definition.intScalar(0), batch, dataset, targets, order) +
          variables.flatMap { values -> values.map { definition.op("Identity", it) } }
      // CheckNumerics is stateful in TensorFlow's op registry, so this must be While, not
      // StatelessWhile.
      val loop =
        definition.node(
          "While",
          initial,
          mapOf(
            "T" to
              AttrValue.newBuilder()
                .setList(AttrValue.ListValue.newBuilder().addAllType(types))
                .build(),
            "cond" to
              AttrValue.newBuilder()
                .setFunc(NameAttrList.newBuilder().setName(cond.signature.name))
                .build(),
            "body" to
              AttrValue.newBuilder()
                .setFunc(NameAttrList.newBuilder().setName(step.signature.name))
                .build(),
            "parallel_iterations" to AttrValue.newBuilder().setI(1).build(),
            "output_shapes" to
              AttrValue.newBuilder()
                .setList(
                  AttrValue.ListValue.newBuilder()
                    .addAllShape(shapes.map { Definition.shape(it).shape }),
                )
                .build(),
          ),
          "training_loop",
        )
      // Commit native variables only after the entire chunk, including every CheckNumerics,
      // succeeds.
      val assigns =
        variables.indices.flatMap { kind ->
          variables[kind].indices.map { layer ->
            definition.node(
              "Assign",
              listOf(variables[kind][layer], "$loop:${5 + kind * layers + layer}"),
              mapOf(
                "T" to Definition.type(definition.dtype),
                "use_locking" to Definition.bool(true),
              ),
            )
          }
        }
      definition.node("NoOp", assigns.map { "^$it" }, emptyMap(), "train")
    }

    private fun batchUpdate(
      definition: Definition,
      hp: Neuro.HyperParameters,
      previous: Array<List<String>>,
      input: String,
      target: String,
      count: String,
    ): Array<Array<String>> {
      val weights = previous[0]
      val biases = previous[1]
      val activation = definition.forward(input, weights, biases, hp)
      val deltas = Array(weights.size) { "" }
      for (layer in weights.indices.reversed()) {
        val output = activation[layer + 1]
        val residual =
          if (layer == weights.lastIndex) definition.op("Sub", target, output)
          else definition.matmul(deltas[layer + 1], weights[layer + 1])
        val derivative =
          definition.op(
            "Mul",
            definition.scalar(hp.beta),
            definition.op("Mul", output, definition.op("Sub", definition.scalar(1.0), output)),
          )
        deltas[layer] = definition.op("Mul", residual, derivative)
      }
      val next = Array(4) { Array(weights.size) { "" } }
      for (layer in weights.indices) {
        val gradient =
          definition.op(
            "RealDiv",
            definition.matmul(deltas[layer], activation[layer], transposeA = true),
            count,
          )
        val biasGradient = definition.reduce("Mean", deltas[layer], intArrayOf(0))
        for ((kind, change) in listOf(0 to gradient, 1 to biasGradient)) {
          val velocity =
            definition.op(
              "AddV2",
              definition.op("Mul", definition.scalar(hp.momentum), previous[kind + 2][layer]),
              definition.op("Mul", definition.scalar(hp.learningRate), change),
            )
          next[kind + 2][layer] = velocity
          next[kind][layer] = definition.op("AddV2", previous[kind][layer], velocity)
        }
      }
      for (kind in next.indices) for (layer in next[kind].indices) {
        next[kind][layer] =
          definition.node(
            "CheckNumerics",
            listOf(next[kind][layer]),
            mapOf(
              "T" to Definition.type(definition.dtype),
              "message" to
                AttrValue.newBuilder()
                  .setS(
                    com.google.protobuf.ByteString.copyFromUtf8(
                      "Training produced non-finite parameters or momentum",
                    ),
                  )
                  .build(),
            ),
          )
      }
      return next
    }

    private fun initialize() {
      val values = ArrayList<Tensor>()
      try {
        val runner = runtime.session.runner()
        for (kind in variables.indices) for (layer in variables[kind].indices) {
          val shape =
            if (kind % 2 == 0) longArrayOf(topology[layer + 1].toLong(), topology[layer].toLong())
            else longArrayOf(topology[layer + 1].toLong())
          val value = tensor(parameters[kind][layer], precision, *shape)
          values += value
          runner
            .feed("initial_${variables[kind][layer]}", value)
            .addTarget("initialize_${variables[kind][layer]}")
        }
        runner.run().close()
      } finally {
        values.asReversed().forEach { it.close() }
      }
    }

    @Synchronized
    override fun train(
      orders: Array<IntArray>,
      batchSize: Int,
      online: Boolean,
    ): NeuroTrainingState {
      check(!closed && !failed) {
        "TensorFlow kernel is closed or failed; reopen from the committed checkpoint."
      }
      require(batchSize > 0)
      require(orders.isEmpty() || source.samples > 0) { "Training requires samples." }
      require(orders.size.toLong() * source.samples <= Int.MAX_VALUE) {
        "Training order chunk is too large."
      }
      require(
        orders.all {
          it.size == source.samples &&
            it.toSet().size == source.samples &&
            it.all { sample -> sample in 0 until source.samples }
        },
      )
      try {
        val runner = runtime.session.runner()
        val result =
          if (orders.isEmpty()) {
            variables.forEach { layer -> layer.forEach { runner.fetch(it) } }
            runner.run()
          } else {
            val flattened = IntArray(orders.size * source.samples)
            orders.forEachIndexed { epoch, indices ->
              indices.copyInto(flattened, epoch * source.samples)
            }
            TInt32.tensorOf(
                Shape.of(flattened.size.toLong()),
                DataBuffers.of(flattened, false, false),
              )
              .use { rows ->
                TInt32.scalarOf(if (online) 1 else minOf(batchSize, source.samples)).use {
                  batchTensor ->
                  repeat(4 * source.weights.size) { runner.fetch("training_loop:${5 + it}") }
                  runner
                    .feed(dataset, inputTensor)
                    .feed(targets, targetTensor)
                    .feed(order, rows)
                    .feed(batch, batchTensor)
                    .addTarget("train")
                    .run()
                }
              }
          }
        return result.use {
          val layers = source.weights.size
          val output =
            Array(4) { kind -> Array(layers) { layer -> doubles(result[kind * layers + layer]) } }
          check(output.all { values -> values.all { buffer -> buffer.all { it.isFinite() } } }) {
            "Training produced non-finite parameters or momentum."
          }
          source.copy(
            topology = topology.copyOf(),
            weights = output[0],
            biases = output[1],
            weightVelocity = output[2],
            biasVelocity = output[3],
            inputs = if (source.sharedDataset) source.inputs else source.inputs.copyOf(),
            targets = if (source.sharedDataset) source.targets else source.targets.copyOf(),
          )
        }
      } catch (failure: Throwable) {
        failed = true
        throw IllegalStateException(
          "TensorFlow training failed; retained the last committed host checkpoint.",
          failure,
        )
      }
    }

    @Synchronized
    override fun close() {
      if (closed) return
      closed = true
      try {
        runtime.close()
      } finally {
        inputTensor.close()
        targetTensor.close()
      }
    }
  }

  private class PrimitiveGraph {
    private val definition = Definition(Neuro.TrainingPrecision.FP64, CPU)
    private val x = definition.placeholder("x", longArrayOf(-1))
    private val y = definition.placeholder("y", longArrayOf(-1))
    private val outputs =
      mapOf(
          "exact" to definition.activation(x, Neuro.SigmoidMode.EXACT),
          "fast" to definition.activation(x, Neuro.SigmoidMode.FAST),
          "product" to definition.op("Mul", x, y),
          "sum" to definition.reduce("Sum", x, intArrayOf(0)),
          "squareSum" to definition.reduce("Sum", definition.op("Square", x), intArrayOf(0)),
        )
        .toMutableMap()
        .also {
          it["norm"] = definition.op("Sqrt", checkNotNull(it["squareSum"]))
          it["xavier"] = definition.op("Sqrt", definition.op("RealDiv", definition.scalar(6.0), x))
        }
    private val runtime = definition.open()

    fun run(name: String, values: DoubleArray, other: DoubleArray? = null): DoubleArray =
      tensor(values, Neuro.TrainingPrecision.FP64, values.size.toLong()).use { input ->
        val runner = runtime.session.runner().feed(x, input).fetch(outputs.getValue(name))
        if (other == null) runner.run().use { doubles(it[0]) }
        else
          tensor(other, Neuro.TrainingPrecision.FP64, other.size.toLong()).use { right ->
            runner.feed(y, right).run().use { doubles(it[0]) }
          }
      }
  }

  internal class RuntimeGraph(val graph: Graph, val session: Session) : AutoCloseable {
    override fun close() {
      try {
        session.close()
      } finally {
        graph.close()
      }
    }
  }

  /** Named TensorFlow operations keep dtype and device decisions inside the numerical boundary. */
  internal class Definition(val precision: Neuro.TrainingPrecision, private val device: String) {
    val dtype =
      if (precision == Neuro.TrainingPrecision.FP64) DataType.DT_DOUBLE else DataType.DT_FLOAT
    private val graph = GraphDef.newBuilder()
    private var sequence = 0

    fun node(
      op: String,
      inputs: List<String>,
      attrs: Map<String, AttrValue>,
      name: String = "n${sequence++}",
    ): String {
      graph.addNode(
        NodeDef.newBuilder()
          .setName(name)
          .setOp(op)
          .setDevice(device)
          .addAllInput(inputs)
          .putAllAttr(attrs),
      )
      return name
    }

    fun op(op: String, vararg inputs: String): String =
      node(op, inputs.toList(), mapOf("T" to type(dtype)))

    fun intOp(op: String, vararg inputs: String): String =
      node(op, inputs.toList(), mapOf("T" to type(DataType.DT_INT32)))

    fun intScalar(value: Int): String =
      node(
        "Const",
        emptyList(),
        mapOf(
          "dtype" to type(DataType.DT_INT32),
          "value" to
            AttrValue.newBuilder()
              .setTensor(
                TensorProto.newBuilder()
                  .setDtype(DataType.DT_INT32)
                  .setTensorShape(TensorShapeProto.getDefaultInstance())
                  .addIntVal(value),
              )
              .build(),
        ),
      )

    fun intVector(value: String): String =
      node(
        "Pack",
        listOf(value),
        mapOf(
          "T" to type(DataType.DT_INT32),
          "N" to AttrValue.newBuilder().setI(1).build(),
          "axis" to AttrValue.newBuilder().setI(0).build(),
        ),
      )

    fun size(value: String): String =
      node(
        "Size",
        listOf(value),
        mapOf(
          "T" to type(DataType.DT_INT32),
          "out_type" to type(DataType.DT_INT32),
        ),
      )

    fun function(value: FunctionDef) {
      graph.libraryBuilder.addFunction(value)
    }

    fun function(name: String, inputs: List<String>, outputs: List<String>): FunctionDef =
      Graph().use { native ->
        native.importGraphDef(graph.build())
        val signature = Signature.builder(name)
        inputs.forEachIndexed { index, input ->
          signature.input("arg$index", native.outputOrThrow(input))
        }
        outputs.forEachIndexed { index, output ->
          signature.output("result$index", native.outputOrThrow(output))
        }
        ConcreteFunction.create(signature.build(), native).use { it.functionDef }
      }

    fun placeholder(name: String, dims: LongArray, dataType: DataType = dtype) =
      node(
        "Placeholder",
        emptyList(),
        mapOf("dtype" to type(dataType), "shape" to shape(dims)),
        name,
      )

    fun scalar(value: Double): String {
      val tensor =
        TensorProto.newBuilder()
          .setDtype(dtype)
          .setTensorShape(TensorShapeProto.getDefaultInstance())
      if (dtype == DataType.DT_DOUBLE) tensor.addDoubleVal(value)
      else tensor.addFloatVal(value.toFloat())
      return node(
        "Const",
        emptyList(),
        mapOf("dtype" to type(dtype), "value" to AttrValue.newBuilder().setTensor(tensor).build()),
      )
    }

    fun ints(values: IntArray): String {
      val tensor =
        TensorProto.newBuilder()
          .setDtype(DataType.DT_INT32)
          .setTensorShape(
            TensorShapeProto.newBuilder()
              .addDim(TensorShapeProto.Dim.newBuilder().setSize(values.size.toLong())),
          )
          .addAllIntVal(values.toList())
      return node(
        "Const",
        emptyList(),
        mapOf(
          "dtype" to type(DataType.DT_INT32),
          "value" to AttrValue.newBuilder().setTensor(tensor).build(),
        ),
      )
    }

    fun matmul(a: String, b: String, transposeA: Boolean = false, transposeB: Boolean = false) =
      node(
        "MatMul",
        listOf(a, b),
        mapOf(
          "T" to type(dtype),
          "transpose_a" to bool(transposeA),
          "transpose_b" to bool(transposeB),
        ),
      )

    fun reduce(op: String, input: String, axes: IntArray, keepDims: Boolean = false) =
      node(
        op,
        listOf(input, ints(axes)),
        mapOf("T" to type(dtype), "Tidx" to type(DataType.DT_INT32), "keep_dims" to bool(keepDims)),
      )

    fun cast(input: String, destination: DataType, source: DataType = DataType.DT_INT32) =
      node(
        "Cast",
        listOf(input),
        mapOf("SrcT" to type(source), "DstT" to type(destination), "Truncate" to bool(false)),
      )

    fun gather(input: String, indices: String): String {
      val axis =
        node(
          "Const",
          emptyList(),
          mapOf(
            "dtype" to type(DataType.DT_INT32),
            "value" to
              AttrValue.newBuilder()
                .setTensor(
                  TensorProto.newBuilder()
                    .setDtype(DataType.DT_INT32)
                    .setTensorShape(TensorShapeProto.getDefaultInstance())
                    .addIntVal(0),
                )
                .build(),
          ),
        )
      return node(
        "GatherV2",
        listOf(input, indices, axis),
        mapOf(
          "Tparams" to type(dtype),
          "Tindices" to type(DataType.DT_INT32),
          "Taxis" to type(DataType.DT_INT32),
          "batch_dims" to AttrValue.newBuilder().setI(0).build(),
        ),
      )
    }

    fun variable(name: String, dims: LongArray): String {
      node(
        "VariableV2",
        emptyList(),
        mapOf(
          "dtype" to type(dtype),
          "shape" to shape(dims),
          "container" to AttrValue.newBuilder().setS(com.google.protobuf.ByteString.EMPTY).build(),
          "shared_name" to
            AttrValue.newBuilder().setS(com.google.protobuf.ByteString.EMPTY).build(),
        ),
        name,
      )
      val initial = placeholder("initial_$name", dims)
      node(
        "Assign",
        listOf(name, initial),
        mapOf("T" to type(dtype), "use_locking" to bool(true)),
        "initialize_$name",
      )
      return name
    }

    fun forward(
      input: String,
      weights: List<String>,
      biases: List<String>,
      hp: Neuro.HyperParameters,
    ): List<String> {
      val values = arrayListOf(input)
      for (layer in weights.indices) values +=
        activation(
          op(
            "Mul",
            scalar(hp.beta),
            op("AddV2", matmul(values.last(), weights[layer], transposeB = true), biases[layer]),
          ),
          hp.sigmoidMode,
        )
      return values
    }

    fun rmse(prediction: String, target: String) =
      op("Sqrt", reduce("Mean", op("Square", op("Sub", target, prediction)), intArrayOf(0, 1)))

    fun activation(input: String, mode: Neuro.SigmoidMode): String {
      if (mode == Neuro.SigmoidMode.EXACT) return op("Sigmoid", input)
      val negative = op("Neg", op("Abs", input))
      val bounded = op("Maximum", negative, scalar(-745.0))
      val exponent =
        cast(cast(op("Mul", bounded, scalar(1.4426950408889634)), DataType.DT_INT32, dtype), dtype)
      val remainder = op("Sub", bounded, op("Mul", exponent, scalar(0.6931471805599453)))
      var polynomial = scalar(0.008333333333333333)
      for (coefficient in
        doubleArrayOf(0.041666666666666664, 0.16666666666666666, 0.5)) polynomial =
        op("AddV2", scalar(coefficient), op("Mul", remainder, polynomial))
      polynomial =
        op(
          "AddV2",
          op("AddV2", scalar(1.0), remainder),
          op("Mul", op("Square", remainder), polynomial),
        )
      val exponential = op("Mul", polynomial, op("Pow", scalar(2.0), exponent))
      val underflow = op("LessEqual", negative, scalar(-745.0))
      val exp =
        node("SelectV2", listOf(underflow, scalar(0.0), exponential), mapOf("T" to type(dtype)))
      val denominator = op("AddV2", scalar(1.0), exp)
      val positive = op("GreaterEqual", input, scalar(0.0))
      return node(
        "SelectV2",
        listOf(positive, op("RealDiv", scalar(1.0), denominator), op("RealDiv", exp, denominator)),
        mapOf("T" to type(dtype)),
      )
    }

    fun open(intraOpThreads: Int = 1, privateThreads: Boolean = false): RuntimeGraph {
      require(intraOpThreads > 0)
      val native = Graph()
      try {
        native.importGraphDef(graph.build())
        val config =
          ConfigProto.newBuilder()
            .setAllowSoftPlacement(false)
            .setInterOpParallelismThreads(1)
            .setIntraOpParallelismThreads(intraOpThreads)
            .setUsePerSessionThreads(privateThreads)
            .setIsolateSessionState(true)
            .setGpuOptions(GPUOptions.newBuilder().setAllowGrowth(true))
            .build()
        return RuntimeGraph(native, Session(native, false, config))
      } catch (failure: Throwable) {
        native.close()
        throw failure
      }
    }

    companion object {
      fun type(value: DataType): AttrValue = AttrValue.newBuilder().setType(value).build()

      fun bool(value: Boolean): AttrValue = AttrValue.newBuilder().setB(value).build()

      fun shape(dims: LongArray): AttrValue =
        AttrValue.newBuilder()
          .setShape(
            TensorShapeProto.newBuilder()
              .addAllDim(dims.map { TensorShapeProto.Dim.newBuilder().setSize(it).build() }),
          )
          .build()
    }
  }

  internal fun tensor(
    values: DoubleArray,
    precision: Neuro.TrainingPrecision,
    vararg dims: Long,
  ): Tensor =
    if (precision == Neuro.TrainingPrecision.FP64)
      TFloat64.tensorOf(Shape.of(*dims), DataBuffers.of(values, false, false))
    else
      TFloat32.tensorOf(
        Shape.of(*dims),
        DataBuffers.of(FloatArray(values.size) { values[it].toFloat() }, false, false),
      )

  internal fun validate(state: NeuroTrainingState): NeuroTrainingState {
    require(state.topology.size >= 2 && state.topology.all { it > 0 }) {
      "Invalid training topology."
    }
    val layers = state.topology.size - 1
    val buffers = arrayOf(state.weights, state.biases, state.weightVelocity, state.biasVelocity)
    require(buffers.all { it.size == layers }) { "Invalid training layer count." }
    for (layer in 0 until layers) {
      require(
        state.weights[layer].size.toLong() ==
          state.topology[layer].toLong() * state.topology[layer + 1] &&
          state.weightVelocity[layer].size == state.weights[layer].size &&
          state.biases[layer].size == state.topology[layer + 1] &&
          state.biasVelocity[layer].size == state.biases[layer].size,
      ) {
        "Invalid parameter shape."
      }
    }
    require(
      state.inputs.size % state.topology.first() == 0 &&
        state.targets.size.toLong() == state.samples.toLong() * state.topology.last(),
    ) {
      "Invalid dataset shape."
    }
    require(
      (buffers.flatMap { it.toList() } + listOf(state.inputs, state.targets)).all { values ->
        values.all { it.isFinite() }
      },
    ) {
      "Training state and dataset must be finite."
    }
    return state
  }

  internal fun doubles(value: Tensor): DoubleArray {
    val size = Math.toIntExact(value.shape().size())
    return when (value) {
      is TFloat64 -> DoubleArray(size).also { value.copyTo(DataBuffers.of(it, false, false)) }
      is TFloat32 ->
        FloatArray(size)
          .also { value.copyTo(DataBuffers.of(it, false, false)) }
          .let { data -> DoubleArray(size) { data[it].toDouble() } }
      else -> error("Unexpected TensorFlow result type: ${value.javaClass.name}")
    }
  }
}
