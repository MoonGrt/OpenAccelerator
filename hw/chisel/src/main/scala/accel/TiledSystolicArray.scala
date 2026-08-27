package accel

import chisel3._
import chisel3.util._
import compute.array._

case class TiledSystolicArrayConfig(
    tileM: Int = 4,
    tileN: Int = 4,
    gridM: Int = 2,
    gridN: Int = 2,
    maxK: Int = 32,
    dataWidth: Int = 8,
    accumulatorWidth: Int = 32
) {
  require(tileM >= 1 && tileM <= 8)
  require(tileN >= 1 && tileN <= 8)
  require(gridM >= 1 && gridM <= 4)
  require(gridN >= 1 && gridN <= 4)
  require(tileM * gridM <= 32)
  require(tileN * gridN <= 32)
  require(maxK >= 1 && maxK <= 32)
}

/** A configurable tile grid with independent lanes and a joined lane-zero mode. */
class TiledSystolicArray(config: TiledSystolicArrayConfig = TiledSystolicArrayConfig())
    extends RawModule {
  private val lanes = config.gridM * config.gridN
  private val portLanes = 16
  private val fullM = config.gridM * config.tileM
  private val fullN = config.gridN * config.tileN
  private val computeWidth =
    log2Ceil((fullM + fullN + config.maxK) max 2)
  private val depthWidth = log2Ceil(config.maxK max 2)
  private val rowWidth = log2Ceil(config.tileM max 2)
  private val columnWidth = log2Ceil(config.tileN max 2)
  private val fullRowWidth = log2Ceil(fullM max 2)
  private val fullColumnWidth = log2Ceil(fullN max 2)

  private def rowIndex(value: UInt): UInt = value(rowWidth - 1, 0)
  private def columnIndex(value: UInt): UInt = value(columnWidth - 1, 0)
  private def depthIndex(value: UInt): UInt = value(depthWidth - 1, 0)

  val clk = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val cfg_join = IO(Input(Bool()))

  private case class LanePort(index: Int) {
    private val prefix = if (index == 0) "" else s"tile${index}_"
    val cfgValid = IO(Input(Bool())).suggestName(prefix + "cfg_valid")
    val cfgReady = IO(Output(Bool())).suggestName(prefix + "cfg_ready")
    val cfgM = IO(Input(UInt(6.W))).suggestName(prefix + "cfg_m")
    val cfgN = IO(Input(UInt(6.W))).suggestName(prefix + "cfg_n")
    val cfgK = IO(Input(UInt(6.W))).suggestName(prefix + "cfg_k")
    val aValid = IO(Input(Bool())).suggestName(prefix + "a_valid")
    val aReady = IO(Output(Bool())).suggestName(prefix + "a_ready")
    val aData = IO(Input(SInt(config.dataWidth.W))).suggestName(prefix + "a_data")
    val bValid = IO(Input(Bool())).suggestName(prefix + "b_valid")
    val bReady = IO(Output(Bool())).suggestName(prefix + "b_ready")
    val bData = IO(Input(SInt(config.dataWidth.W))).suggestName(prefix + "b_data")
    val startValid = IO(Input(Bool())).suggestName(prefix + "start_valid")
    val startReady = IO(Output(Bool())).suggestName(prefix + "start_ready")
    val cValid = IO(Output(Bool())).suggestName(prefix + "c_valid")
    val cReady = IO(Input(Bool())).suggestName(prefix + "c_ready")
    val cData = IO(Output(SInt(config.accumulatorWidth.W))).suggestName(prefix + "c_data")
  }
  private val lanePorts = Seq.tabulate(portLanes)(LanePort)
  private val cfgValid = lanePorts.map(_.cfgValid)
  private val cfgReady = lanePorts.map(_.cfgReady)
  private val cfgM = lanePorts.map(_.cfgM)
  private val cfgN = lanePorts.map(_.cfgN)
  private val cfgK = lanePorts.map(_.cfgK)
  private val aValid = lanePorts.map(_.aValid)
  private val aReady = lanePorts.map(_.aReady)
  private val aData = lanePorts.map(_.aData)
  private val bValid = lanePorts.map(_.bValid)
  private val bReady = lanePorts.map(_.bReady)
  private val bData = lanePorts.map(_.bData)
  private val startValid = lanePorts.map(_.startValid)
  private val startReady = lanePorts.map(_.startReady)
  private val cValid = lanePorts.map(_.cValid)
  private val cReady = lanePorts.map(_.cReady)
  private val cData = lanePorts.map(_.cData)
  for (lane <- lanes until portLanes) {
    cfgReady(lane) := false.B
    aReady(lane) := false.B
    bReady(lane) := false.B
    startReady(lane) := false.B
    cValid(lane) := false.B
    cData(lane) := 0.S
  }

  withClockAndReset(clk, reset) {
    val sLoad :: sClear :: sCompute :: sOutput :: Nil = Enum(4)
    val joinMode = RegInit(false.B)
    val state = RegInit(VecInit(Seq.fill(lanes)(sLoad)))
    val configured = RegInit(VecInit(Seq.fill(lanes)(false.B)))
    val activeM = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val activeN = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val activeK = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val aMemory = Seq.fill(lanes)(
      RegInit(
        VecInit(
          Seq.fill(config.tileM)(
            VecInit(Seq.fill(config.maxK)(0.S(config.dataWidth.W)))
          )
        )
      )
    )
    val bMemory = Seq.fill(lanes)(
      RegInit(
        VecInit(
          Seq.fill(config.tileN)(
            VecInit(Seq.fill(config.maxK)(0.S(config.dataWidth.W)))
          )
        )
      )
    )
    val aRow = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val aDepth = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val bDepth = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val bCol = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val aDone = RegInit(VecInit(Seq.fill(lanes)(false.B)))
    val bDone = RegInit(VecInit(Seq.fill(lanes)(false.B)))
    val aHasData = RegInit(VecInit(Seq.fill(lanes)(false.B)))
    val bHasData = RegInit(VecInit(Seq.fill(lanes)(false.B)))
    val computeCycle =
      RegInit(VecInit(Seq.fill(lanes)(0.U(computeWidth.W))))
    val outputRow = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))
    val outputCol = RegInit(VecInit(Seq.fill(lanes)(0.U(6.W))))

    def clearLoadState(lane: Int): Unit = {
      aRow(lane) := 0.U
      aDepth(lane) := 0.U
      bDepth(lane) := 0.U
      bCol(lane) := 0.U
      aDone(lane) := false.B
      bDone(lane) := false.B
      aHasData(lane) := false.B
      bHasData(lane) := false.B
    }
    def configureLane(lane: Int): Unit = {
      configured(lane) := true.B
      activeM(lane) := cfgM(lane)
      activeN(lane) := cfgN(lane)
      activeK(lane) := cfgK(lane)
      state(lane) := sLoad
      clearLoadState(lane)
    }

    val allIdleAndEmpty = (0 until lanes)
      .map { lane =>
        state(lane) === sLoad && !aHasData(lane) && !bHasData(lane)
      }
      .reduce(_ && _)
    val lane0SmallDimensions =
      cfgM(0) =/= 0.U && cfgM(0) <= config.tileM.U &&
        cfgN(0) =/= 0.U && cfgN(0) <= config.tileN.U &&
        cfgK(0) =/= 0.U && cfgK(0) <= config.maxK.U
    val joinedDimensions =
      cfgM(0) =/= 0.U && cfgM(0) <= fullM.U &&
        cfgN(0) =/= 0.U && cfgN(0) <= fullN.U &&
        cfgK(0) =/= 0.U && cfgK(0) <= config.maxK.U
    cfgReady(0) := Mux(
      cfg_join,
      allIdleAndEmpty && joinedDimensions,
      Mux(
        joinMode,
        allIdleAndEmpty && lane0SmallDimensions,
        state(0) === sLoad && !aHasData(0) && !bHasData(0) &&
          lane0SmallDimensions
      )
    )
    for (lane <- 1 until lanes) {
      val dimensionsValid =
        cfgM(lane) =/= 0.U && cfgM(lane) <= config.tileM.U &&
          cfgN(lane) =/= 0.U && cfgN(lane) <= config.tileN.U &&
          cfgK(lane) =/= 0.U && cfgK(lane) <= config.maxK.U
      cfgReady(lane) := !joinMode && !(cfgValid(0) && cfg_join) &&
        state(lane) === sLoad && !aHasData(lane) &&
        !bHasData(lane) && dimensionsValid
    }

    when(cfgValid(0) && cfgReady(0)) {
      when(cfg_join) {
        joinMode := true.B
        configureLane(0)
        for (lane <- 1 until lanes) {
          configured(lane) := false.B
          state(lane) := sLoad
          clearLoadState(lane)
        }
      }.otherwise {
        when(joinMode) {
          for (lane <- 1 until lanes) {
            configured(lane) := false.B
            state(lane) := sLoad
            clearLoadState(lane)
          }
        }
        joinMode := false.B
        configureLane(0)
      }
    }
    for (lane <- 1 until lanes)
      when(cfgValid(lane) && cfgReady(lane)) {
        configureLane(lane)
      }

    for (lane <- 0 until lanes) {
      val laneEnabled = if (lane == 0) true.B else !joinMode
      val joiningNow = cfgValid(0) && cfg_join
      aReady(lane) := laneEnabled &&
        (if (lane == 0) true.B else !joiningNow) &&
        state(lane) === sLoad && configured(lane) &&
        !aDone(lane) && !cfgValid(lane)
      bReady(lane) := laneEnabled &&
        (if (lane == 0) true.B else !joiningNow) &&
        state(lane) === sLoad && configured(lane) &&
        !bDone(lane) && !cfgValid(lane)
      startReady(lane) := laneEnabled && state(lane) === sLoad &&
        configured(lane) && aDone(lane) && bDone(lane)
    }

    when(aValid(0) && aReady(0)) {
      when(joinMode) {
        for (tileRow <- 0 until config.gridM)
          when(
            aRow(0) >= (tileRow * config.tileM).U &&
              aRow(0) < ((tileRow + 1) * config.tileM).U
          ) {
            val tile = tileRow * config.gridN
            aMemory(tile)(rowIndex(aRow(0) - (tileRow * config.tileM).U))(
              depthIndex(aDepth(0))
            ) := aData(0)
          }
      }.otherwise {
        aMemory(0)(rowIndex(aRow(0)))(depthIndex(aDepth(0))) := aData(0)
      }
      aHasData(0) := true.B
      when(aDepth(0) === activeK(0) - 1.U) {
        aDepth(0) := 0.U
        when(aRow(0) === activeM(0) - 1.U) {
          aDone(0) := true.B
        }.otherwise {
          aRow(0) := aRow(0) + 1.U
        }
      }.otherwise {
        aDepth(0) := aDepth(0) + 1.U
      }
    }
    when(bValid(0) && bReady(0)) {
      when(joinMode) {
        for (tileCol <- 0 until config.gridN)
          when(
            bCol(0) >= (tileCol * config.tileN).U &&
              bCol(0) < ((tileCol + 1) * config.tileN).U
          ) {
            bMemory(tileCol)(columnIndex(bCol(0) - (tileCol * config.tileN).U))(
              depthIndex(bDepth(0))
            ) := bData(0)
          }
      }.otherwise {
        bMemory(0)(columnIndex(bCol(0)))(depthIndex(bDepth(0))) := bData(0)
      }
      bHasData(0) := true.B
      when(bCol(0) === activeN(0) - 1.U) {
        bCol(0) := 0.U
        when(bDepth(0) === activeK(0) - 1.U) {
          bDone(0) := true.B
        }.otherwise {
          bDepth(0) := bDepth(0) + 1.U
        }
      }.otherwise {
        bCol(0) := bCol(0) + 1.U
      }
    }
    for (lane <- 1 until lanes) {
      when(aValid(lane) && aReady(lane)) {
        aMemory(lane)(rowIndex(aRow(lane)))(depthIndex(aDepth(lane))) := aData(lane)
        aHasData(lane) := true.B
        when(aDepth(lane) === activeK(lane) - 1.U) {
          aDepth(lane) := 0.U
          when(aRow(lane) === activeM(lane) - 1.U) {
            aDone(lane) := true.B
          }.otherwise {
            aRow(lane) := aRow(lane) + 1.U
          }
        }.otherwise {
          aDepth(lane) := aDepth(lane) + 1.U
        }
      }
      when(bValid(lane) && bReady(lane)) {
        bMemory(lane)(columnIndex(bCol(lane)))(depthIndex(bDepth(lane))) := bData(lane)
        bHasData(lane) := true.B
        when(bCol(lane) === activeN(lane) - 1.U) {
          bCol(lane) := 0.U
          when(bDepth(lane) === activeK(lane) - 1.U) {
            bDone(lane) := true.B
          }.otherwise {
            bDepth(lane) := bDepth(lane) + 1.U
          }
        }.otherwise {
          bCol(lane) := bCol(lane) + 1.U
        }
      }
    }

    val arrays = Seq.fill(lanes)(
      Module(
        new SystolicArray(
          SystolicConfig(
            rows = config.tileM,
            cols = config.tileN,
            depth = config.maxK,
            dataWidth = config.dataWidth,
            weightWidth = config.dataWidth,
            accumulatorWidth = config.accumulatorWidth,
            exportBoundary = lanes > 1
          )
        )
      )
    )
    for (tile <- 0 until lanes) {
      arrays(tile).io.clear :=
        (joinMode && state(0) === sClear) ||
          (!joinMode && state(tile) === sClear)
      for (row <- 0 until config.tileM) {
        arrays(tile).io.aLeft(row) := 0.S
        arrays(tile).io.aValid(row) := false.B
      }
      for (col <- 0 until config.tileN) {
        arrays(tile).io.bTop(col) := 0.S
        arrays(tile).io.bValid(col) := false.B
      }
    }

    when(joinMode) {
      for (tile <- 0 until lanes; row <- 0 until config.tileM) {
        val tileRow = tile / config.gridN
        val tileCol = tile % config.gridN
        if (tileCol == 0) {
          val globalRow = tileRow * config.tileM + row
          val active = state(0) === sCompute &&
            globalRow.U < activeM(0) &&
            computeCycle(0) >= globalRow.U &&
            computeCycle(0) < globalRow.U + activeK(0)
          val depthIndex = WireDefault(0.U(depthWidth.W))
          when(active) {
            depthIndex := computeCycle(0) - globalRow.U
          }
          arrays(tile).io.aLeft(row) := aMemory(tile)(row)(depthIndex)
          arrays(tile).io.aValid(row) := active
        } else {
          arrays(tile).io.aLeft(row) := arrays(tile - 1).io.aRight(row)
          arrays(tile).io.aValid(row) :=
            arrays(tile - 1).io.aValidRight(row)
        }
      }
      for (tile <- 0 until lanes; col <- 0 until config.tileN) {
        val tileRow = tile / config.gridN
        val tileCol = tile % config.gridN
        if (tileRow == 0) {
          val globalCol = tileCol * config.tileN + col
          val active = state(0) === sCompute &&
            globalCol.U < activeN(0) &&
            computeCycle(0) >= globalCol.U &&
            computeCycle(0) < globalCol.U + activeK(0)
          val depthIndex = WireDefault(0.U(depthWidth.W))
          when(active) {
            depthIndex := computeCycle(0) - globalCol.U
          }
          arrays(tile).io.bTop(col) := bMemory(tile)(col)(depthIndex)
          arrays(tile).io.bValid(col) := active
        } else {
          arrays(tile).io.bTop(col) :=
            arrays(tile - config.gridN).io.bBottom(col)
          arrays(tile).io.bValid(col) :=
            arrays(tile - config.gridN).io.bValidBottom(col)
        }
      }
    }.otherwise {
      for (tile <- 0 until lanes; row <- 0 until config.tileM) {
        val active = state(tile) === sCompute && row.U < activeM(tile) &&
          computeCycle(tile) >= row.U &&
          computeCycle(tile) < row.U + activeK(tile)
        val depthIndex = WireDefault(0.U(depthWidth.W))
        when(active) {
          depthIndex := computeCycle(tile) - row.U
        }
        arrays(tile).io.aLeft(row) := aMemory(tile)(row)(depthIndex)
        arrays(tile).io.aValid(row) := active
      }
      for (tile <- 0 until lanes; col <- 0 until config.tileN) {
        val active = state(tile) === sCompute && col.U < activeN(tile) &&
          computeCycle(tile) >= col.U &&
          computeCycle(tile) < col.U + activeK(tile)
        val depthIndex = WireDefault(0.U(depthWidth.W))
        when(active) {
          depthIndex := computeCycle(tile) - col.U
        }
        arrays(tile).io.bTop(col) := bMemory(tile)(col)(depthIndex)
        arrays(tile).io.bValid(col) := active
      }
    }

    val joinedResult =
      Wire(Vec(fullM, Vec(fullN, SInt(config.accumulatorWidth.W))))
    for (row <- 0 until fullM; col <- 0 until fullN) {
      val tile = (row / config.tileM) * config.gridN +
        (col / config.tileN)
      joinedResult(row)(col) :=
        arrays(tile).io.result(row % config.tileM)(col % config.tileN)
    }
    for (lane <- 0 until lanes) {
      cValid(lane) := state(lane) === sOutput &&
        (if (lane == 0) true.B else !joinMode)
      cData(lane) := arrays(lane).io.result(rowIndex(outputRow(lane)))(columnIndex(outputCol(lane)))
    }
    when(joinMode) {
      cData(0) := joinedResult(outputRow(0)(fullRowWidth - 1, 0))(
        outputCol(0)(fullColumnWidth - 1, 0)
      )
    }

    def runStateMachine(lane: Int): Unit = {
      val lastComputeCycle = Wire(UInt(computeWidth.W))
      lastComputeCycle :=
        activeK(lane) +& activeM(lane) +& activeN(lane) - 3.U
      switch(state(lane)) {
        is(sLoad) {
          when(startValid(lane) && startReady(lane)) {
            state(lane) := sClear
            computeCycle(lane) := 0.U
            outputRow(lane) := 0.U
            outputCol(lane) := 0.U
          }
        }
        is(sClear) {
          state(lane) := sCompute
          computeCycle(lane) := 0.U
        }
        is(sCompute) {
          when(computeCycle(lane) === lastComputeCycle) {
            state(lane) := sOutput
            outputRow(lane) := 0.U
            outputCol(lane) := 0.U
          }.otherwise {
            computeCycle(lane) := computeCycle(lane) + 1.U
          }
        }
        is(sOutput) {
          when(cValid(lane) && cReady(lane)) {
            when(outputCol(lane) === activeN(lane) - 1.U) {
              outputCol(lane) := 0.U
              when(outputRow(lane) === activeM(lane) - 1.U) {
                state(lane) := sLoad
                clearLoadState(lane)
              }.otherwise {
                outputRow(lane) := outputRow(lane) + 1.U
              }
            }.otherwise {
              outputCol(lane) := outputCol(lane) + 1.U
            }
          }
        }
      }
    }
    when(joinMode) {
      runStateMachine(0)
    }.otherwise {
      for (lane <- 0 until lanes) runStateMachine(lane)
    }
  }
}

object TiledSystolicArrayElaborate {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "../build/rtl/chisel"
    val tileM = if (args.length > 1) args(1).toInt else 4
    val tileN = if (args.length > 2) args(2).toInt else 4
    val gridM = if (args.length > 3) args(3).toInt else 2
    val gridN = if (args.length > 4) args(4).toInt else 2
    val maxK = if (args.length > 5) args(5).toInt else 32
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(
      new TiledSystolicArray(TiledSystolicArrayConfig(tileM, tileN, gridM, gridN, maxK)),
      Array("--target-dir", target),
      Array("--disable-all-randomization")
    )
  }
}
