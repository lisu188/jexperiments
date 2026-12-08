package com.lis.neuro

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import org.junit.jupiter.api.Assertions.*
import org.junit.jupiter.api.Test

/**
 * Tests the real asynchronous scheduler with TensorFlow CPU kernels; hardware acceptance remains
 * separate.
 */
class OptimizedGpuSearchTest {
  private fun data() =
    ArchitectureSearchData.split(
      NeuroLearningSets.create(NeuroLearningSets.Kind.SPIRAL, 42),
      0.2,
      42,
      "Spiral",
    )

  private fun config(
    precision: Neuro.TrainingPrecision = Neuro.TrainingPrecision.FP64,
    epochs: Int = 7,
    strategy: ArchitectureSearchStrategy = ArchitectureSearchStrategy.EXHAUSTIVE,
  ) =
    ArchitectureSearchConfig(
      minWidth = 4,
      maxWidth = 16,
      maxLayers = 2,
      maxParameters = 1024,
      seeds = listOf(1, 42),
      requiredSuccesses = 2,
      maxEpochs = epochs,
      checkEvery = 3,
      targetRmse = 0.9,
      parallelism = 2,
      maxTrials = 6,
      strategy = strategy,
      initialHidden = listOf(4),
      backend = TrainingBackend.GPU,
      engine = TrainingEngine.SMALL,
      precision = precision,
      execution = ArchitectureExecution.OPTIMIZED,
    )

  @Test
  fun heterogeneousSpiralTrialsUseBoundedWorkersActualQueueProvenanceAndStrictReplay() {
    for (precision in Neuro.TrainingPrecision.entries) {
      val identity = "heterogeneous-search-$precision"
      val driver = SearchTensorFlowKernels(precision, identity)
      val engine =
        NeuroArchitectureSearch(
          openTensorFlowService = { format, batch ->
            TensorFlowSearchService(format, batch, driver::open)
          },
        )
      val snapshots = ArrayList<ArchitectureSearchProgress>()
      val manifest =
        listOf(
          NetworkArchitecture(listOf(4)),
          NetworkArchitecture(listOf(8, 4)),
          NetworkArchitecture(listOf(16, 8)),
        )
      val report = engine.searchManifest(data(), config(precision), manifest, snapshots::add)
      assertEquals(ArchitectureTermination.COMPLETED, report.termination)
      assertEquals(3, report.evaluated)
      assertEquals(0, report.numericalFailures)
      assertTrue(report.peakWorkers in 1..2)
      assertTrue(report.peakResidentModels in 1..64)
      assertTrue(report.gpuBatches > 0)
      assertTrue(
        snapshots.all {
          it.activeWorkers in 0..2 && it.residentModels in 0..64 && it.queuedGpuRequests in 0..64
        },
      )
      assertEquals(driver.opened, driver.closed)
      assertTrue(driver.threads.all { it.startsWith("jneuro-search-tensorflow") })
      for (candidate in report.candidates) for (trial in candidate.trials) {
        assertEquals(ArchitectureTrialRoute.TENSORFLOW_QUEUE, trial.route)
        assertEquals(ArchitectureExecution.OPTIMIZED, trial.execution)
        assertEquals(7, trial.epochs)
        assertEquals(7L * 176, trial.sampleUpdates)
        assertEquals(listOf(0, 3, 6, 7), trial.history.map { it.epoch })
        assertEquals(precision.name, trial.deviceInfo!!.precision)
        assertTrue(trial.deviceInfo.kernelVersion.contains("tensorflow", ignoreCase = true))
        assertTrue(
          trial.timings!!.trainingNanos > 0 &&
            trial.timings.scoringNanos > 0 &&
            trial.timings.closeNanos > 0,
        )
      }
      val candidate = report.candidates.first()
      val trial = candidate.trials.first()
      NeuroStudio(
          StudioConfig(dataset = NeuroLearningSets.Kind.SPIRAL),
          openSearchTensorFlow = { format, batch ->
            TensorFlowSearchService(
              format,
              batch,
              SearchTensorFlowKernels(format, identity)::open,
              maximumModels = 1,
            )
          },
        )
        .use { studio ->
          assertTrue(studio.replayArchitecture(report, candidate, trial))
          assertEquals(trial.bestEpoch, studio.epochs)
          assertEquals(176, studio.frame().samples.size)
          assertArrayEquals(
            trial.snapshot!!.parameters(),
            studio.frame().diagnostics.parameters(),
            1e-10,
          )
        }
      NeuroStudio(
          StudioConfig(dataset = NeuroLearningSets.Kind.SPIRAL),
          openSearchTensorFlow = { format, batch ->
            TensorFlowSearchService(
              format,
              batch,
              SearchTensorFlowKernels(format, "other-device")::open,
              maximumModels = 1,
            )
          },
        )
        .use { studio ->
          assertThrows(IllegalStateException::class.java) {
            studio.replayArchitecture(report, candidate, trial)
          }
          assertEquals(0, studio.epochs)
          assertEquals(220, studio.frame().samples.size)
        }
    }
  }

  @Test
  fun adaptiveQueueCompletesFullBudgetsAndCancellationDrainsNativeWork() {
    val driver = SearchTensorFlowKernels(identity = "adaptive-queue")
    val search =
      NeuroArchitectureSearch(
        openTensorFlowService = { format, batch ->
          TensorFlowSearchService(format, batch, driver::open)
        },
      )
    val report = search.search(data(), config(strategy = ArchitectureSearchStrategy.ADAPTIVE))
    assertEquals(ArchitectureTermination.TRIAL_BUDGET, report.termination)
    assertEquals(3, report.evaluated)
    assertEquals(3, report.lineage.size)
    assertTrue(report.candidates.all { it.valid && it.trials.all { trial -> trial.epochs == 7 } })
    assertEquals(driver.opened, driver.closed)

    val stopped = AtomicBoolean()
    val cancelledDriver =
      SearchTensorFlowKernels(identity = "cancelled-queue").apply {
        beforeTrain = { stopped.set(true) }
      }
    val cancelled =
      NeuroArchitectureSearch(
          openTensorFlowService = { format, batch ->
            TensorFlowSearchService(format, batch, cancelledDriver::open)
          },
        )
        .searchManifest(
          data(),
          config(epochs = 9999),
          listOf(NetworkArchitecture(listOf(4))),
          cancelled = stopped::get,
        )
    assertEquals(ArchitectureTermination.CANCELLED, cancelled.termination)
    assertNull(cancelled.selection.recommended)
    assertTrue(
      cancelled.candidates.single().trials.all { it.state == ArchitectureTrialState.CANCELLED },
    )
    assertTrue(cancelled.candidates.single().trials.sumOf { it.epochs } > 0)
    assertEquals(cancelledDriver.opened, cancelledDriver.closed)
  }

  @Test
  fun originalNativeFailureAndObserverFailureReleaseEveryAdmittedModel() {
    val original =
      IllegalStateException("primary transfer failure", InterruptedException("native cause"))
    val driver =
      SearchTensorFlowKernels(identity = "failed-queue").apply { beforeTrain = { throw original } }
    val report =
      NeuroArchitectureSearch(
          openTensorFlowService = { format, batch ->
            TensorFlowSearchService(format, batch, driver::open)
          },
        )
        .searchManifest(data(), config(), listOf(NetworkArchitecture(listOf(4))))
    assertTrue(report.candidates.single().trials.all { it.state == ArchitectureTrialState.FAILED })
    assertTrue(report.candidates.single().trials.any { it.failure == original.message })
    assertNull(report.selection.recommended)
    assertEquals(driver.opened, driver.closed)

    val releaseLaunch = CountDownLatch(1)
    val observerDriver =
      SearchTensorFlowKernels(identity = "observer-queue").apply {
        beforeTrain = {
          check(releaseLaunch.await(5, TimeUnit.SECONDS)) {
            "Observer failed to release native work"
          }
        }
      }
    val observer = IllegalStateException("progress observer failed")
    val failure =
      assertThrows(IllegalStateException::class.java) {
        NeuroArchitectureSearch(
            openTensorFlowService = { format, batch ->
              TensorFlowSearchService(format, batch, observerDriver::open)
            },
          )
          .searchManifest(
            data(),
            config(epochs = 1000),
            listOf(NetworkArchitecture(listOf(4))),
            {
              if (it.running.isNotEmpty()) {
                releaseLaunch.countDown()
                throw observer
              }
            },
          )
      }
    assertSame(observer, failure)
    assertEquals(observerDriver.opened, observerDriver.closed)
    assertTrue(
      Thread.getAllStackTraces().keys.none { it.isAlive && it.name.startsWith("jneuro-search-") },
    )
  }
}
