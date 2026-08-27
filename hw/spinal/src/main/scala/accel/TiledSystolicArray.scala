package accel

import compute.array._
import spinal.core._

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

/** A generation-time configurable grid of independently usable systolic tiles.
  *
  * In independent mode each lane owns one tile. Lane zero may set cfg_join during configuration to
  * reserve the whole grid and expose a compact gridM*tileM by gridN*tileN matrix-multiplication
  * interface.
  */
class TiledSystolicArray(config: TiledSystolicArrayConfig = TiledSystolicArrayConfig())
    extends Component {
  private val lanes = config.gridM * config.gridN
  private val portLanes = 16
  private val fullM = config.gridM * config.tileM
  private val fullN = config.gridN * config.tileN
  private val computeWidth =
    log2Up(fullM + fullN + config.maxK max 2)
  private val arrayConfig = SystolicConfig(
    rows = config.tileM,
    cols = config.tileN,
    depth = config.maxK,
    dataWidth = config.dataWidth,
    weightWidth = config.dataWidth,
    accumulatorWidth = config.accumulatorWidth,
    exportBoundary = lanes > 1
  )

  val io = new Bundle {
    val cfgValid = in Vec (Bool(), portLanes)
    val cfgReady = out Vec (Bool(), portLanes)
    val cfgM = in Vec (UInt(6 bits), portLanes)
    val cfgN = in Vec (UInt(6 bits), portLanes)
    val cfgK = in Vec (UInt(6 bits), portLanes)
    val cfgJoin = in Bool ()
    val aValid = in Vec (Bool(), portLanes)
    val aReady = out Vec (Bool(), portLanes)
    val aData = in Vec (SInt(config.dataWidth bits), portLanes)
    val bValid = in Vec (Bool(), portLanes)
    val bReady = out Vec (Bool(), portLanes)
    val bData = in Vec (SInt(config.dataWidth bits), portLanes)
    val startValid = in Vec (Bool(), portLanes)
    val startReady = out Vec (Bool(), portLanes)
    val cValid = out Vec (Bool(), portLanes)
    val cReady = in Vec (Bool(), portLanes)
    val cData = out Vec (SInt(config.accumulatorWidth bits), portLanes)
  }
  noIoPrefix()

  for (lane <- 0 until portLanes) {
    val prefix = if (lane == 0) "" else s"tile${lane}_"
    io.cfgValid(lane).setName(prefix + "cfg_valid")
    io.cfgReady(lane).setName(prefix + "cfg_ready")
    io.cfgM(lane).setName(prefix + "cfg_m")
    io.cfgN(lane).setName(prefix + "cfg_n")
    io.cfgK(lane).setName(prefix + "cfg_k")
    io.aValid(lane).setName(prefix + "a_valid")
    io.aReady(lane).setName(prefix + "a_ready")
    io.aData(lane).setName(prefix + "a_data")
    io.bValid(lane).setName(prefix + "b_valid")
    io.bReady(lane).setName(prefix + "b_ready")
    io.bData(lane).setName(prefix + "b_data")
    io.startValid(lane).setName(prefix + "start_valid")
    io.startReady(lane).setName(prefix + "start_ready")
    io.cValid(lane).setName(prefix + "c_valid")
    io.cReady(lane).setName(prefix + "c_ready")
    io.cData(lane).setName(prefix + "c_data")
  }
  io.cfgJoin.setName("cfg_join")
  for (lane <- lanes until portLanes) {
    io.cfgReady(lane) := False
    io.aReady(lane) := False
    io.bReady(lane) := False
    io.startReady(lane) := False
    io.cValid(lane) := False
    io.cData(lane) := 0
  }

  object State extends SpinalEnum {
    val load, clear, compute, output = newElement()
  }

  val joinMode = Reg(Bool()) init False
  val state = Array.fill(lanes)(Reg(State()) init (State.load))
  val configured = Array.fill(lanes)(Reg(Bool()) init False)
  val activeM = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val activeN = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val activeK = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)

  val aMemory = Array.tabulate(lanes) { _ =>
    Vec(
      Vec(Reg(SInt(config.dataWidth bits)) init 0, config.maxK),
      config.tileM
    )
  }
  val bMemory = Array.tabulate(lanes) { _ =>
    Vec(
      Vec(Reg(SInt(config.dataWidth bits)) init 0, config.maxK),
      config.tileN
    )
  }

  val aRow = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val aDepth = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val bDepth = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val bCol = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val aDone = Array.fill(lanes)(Reg(Bool()) init False)
  val bDone = Array.fill(lanes)(Reg(Bool()) init False)
  val aHasData = Array.fill(lanes)(Reg(Bool()) init False)
  val bHasData = Array.fill(lanes)(Reg(Bool()) init False)
  val computeCycle =
    Array.fill(lanes)(Reg(UInt(computeWidth bits)) init 0)
  val outputRow = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)
  val outputCol = Array.fill(lanes)(Reg(UInt(6 bits)) init 0)

  def clearLoadState(lane: Int): Unit = {
    aRow(lane) := 0
    aDepth(lane) := 0
    bDepth(lane) := 0
    bCol(lane) := 0
    aDone(lane) := False
    bDone(lane) := False
    aHasData(lane) := False
    bHasData(lane) := False
  }

  def configureLane(lane: Int): Unit = {
    configured(lane) := True
    activeM(lane) := io.cfgM(lane)
    activeN(lane) := io.cfgN(lane)
    activeK(lane) := io.cfgK(lane)
    state(lane) := State.load
    clearLoadState(lane)
  }

  val allIdleAndEmpty = (0 until lanes)
    .map(lane => state(lane) === State.load && !aHasData(lane) && !bHasData(lane))
    .reduce(_ && _)
  val lane0SmallDimensions =
    io.cfgM(0) =/= 0 && io.cfgM(0) <= config.tileM &&
      io.cfgN(0) =/= 0 && io.cfgN(0) <= config.tileN &&
      io.cfgK(0) =/= 0 && io.cfgK(0) <= config.maxK
  val joinedDimensions =
    io.cfgM(0) =/= 0 && io.cfgM(0) <= fullM &&
      io.cfgN(0) =/= 0 && io.cfgN(0) <= fullN &&
      io.cfgK(0) =/= 0 && io.cfgK(0) <= config.maxK

  io.cfgReady(0) := False
  when(io.cfgJoin) {
    io.cfgReady(0) := allIdleAndEmpty && joinedDimensions
  } otherwise {
    when(joinMode) {
      io.cfgReady(0) := allIdleAndEmpty && lane0SmallDimensions
    } otherwise {
      io.cfgReady(0) := state(0) === State.load &&
        !aHasData(0) && !bHasData(0) && lane0SmallDimensions
    }
  }

  for (lane <- 1 until lanes) {
    val dimensionsValid =
      io.cfgM(lane) =/= 0 && io.cfgM(lane) <= config.tileM &&
        io.cfgN(lane) =/= 0 && io.cfgN(lane) <= config.tileN &&
        io.cfgK(lane) =/= 0 && io.cfgK(lane) <= config.maxK
    io.cfgReady(lane) := !joinMode &&
      !(io.cfgValid(0) && io.cfgJoin) &&
      state(lane) === State.load &&
      !aHasData(lane) && !bHasData(lane) && dimensionsValid
  }

  when(io.cfgValid(0) && io.cfgReady(0)) {
    when(io.cfgJoin) {
      joinMode := True
      configureLane(0)
      for (lane <- 1 until lanes) {
        configured(lane) := False
        state(lane) := State.load
        clearLoadState(lane)
      }
    } otherwise {
      when(joinMode) {
        for (lane <- 1 until lanes) {
          configured(lane) := False
          state(lane) := State.load
          clearLoadState(lane)
        }
      }
      joinMode := False
      configureLane(0)
    }
  }
  for (lane <- 1 until lanes)
    when(io.cfgValid(lane) && io.cfgReady(lane)) {
      configureLane(lane)
    }

  for (lane <- 0 until lanes) {
    val laneEnabled = if (lane == 0) True else !joinMode
    val joiningNow = io.cfgValid(0) && io.cfgJoin
    io.aReady(lane) := laneEnabled &&
      !(if (lane == 0) False else joiningNow) &&
      state(lane) === State.load && configured(lane) &&
      !aDone(lane) && !io.cfgValid(lane)
    io.bReady(lane) := laneEnabled &&
      !(if (lane == 0) False else joiningNow) &&
      state(lane) === State.load && configured(lane) &&
      !bDone(lane) && !io.cfgValid(lane)
    io.startReady(lane) := laneEnabled &&
      state(lane) === State.load && configured(lane) &&
      aDone(lane) && bDone(lane)
  }

  when(io.aValid(0) && io.aReady(0)) {
    when(joinMode) {
      for (tileRow <- 0 until config.gridM)
        when(
          (if (tileRow == 0) True else aRow(0) >= tileRow * config.tileM) &&
            aRow(0) < (tileRow + 1) * config.tileM
        ) {
          val tile = tileRow * config.gridN
          aMemory(tile)((aRow(0) - tileRow * config.tileM).resized)(
            aDepth(0).resized
          ) := io.aData(0)
        }
    } otherwise {
      aMemory(0)(aRow(0).resized)(aDepth(0).resized) := io.aData(0)
    }
    aHasData(0) := True
    when(aDepth(0) === activeK(0) - 1) {
      aDepth(0) := 0
      when(aRow(0) === activeM(0) - 1) {
        aDone(0) := True
      } otherwise {
        aRow(0) := aRow(0) + 1
      }
    } otherwise {
      aDepth(0) := aDepth(0) + 1
    }
  }

  when(io.bValid(0) && io.bReady(0)) {
    when(joinMode) {
      for (tileCol <- 0 until config.gridN)
        when(
          (if (tileCol == 0) True else bCol(0) >= tileCol * config.tileN) &&
            bCol(0) < (tileCol + 1) * config.tileN
        ) {
          bMemory(tileCol)((bCol(0) - tileCol * config.tileN).resized)(
            bDepth(0).resized
          ) := io.bData(0)
        }
    } otherwise {
      bMemory(0)(bCol(0).resized)(bDepth(0).resized) := io.bData(0)
    }
    bHasData(0) := True
    when(bCol(0) === activeN(0) - 1) {
      bCol(0) := 0
      when(bDepth(0) === activeK(0) - 1) {
        bDone(0) := True
      } otherwise {
        bDepth(0) := bDepth(0) + 1
      }
    } otherwise {
      bCol(0) := bCol(0) + 1
    }
  }

  for (lane <- 1 until lanes) {
    when(io.aValid(lane) && io.aReady(lane)) {
      aMemory(lane)(aRow(lane).resized)(
        aDepth(lane).resized
      ) := io.aData(lane)
      aHasData(lane) := True
      when(aDepth(lane) === activeK(lane) - 1) {
        aDepth(lane) := 0
        when(aRow(lane) === activeM(lane) - 1) {
          aDone(lane) := True
        } otherwise {
          aRow(lane) := aRow(lane) + 1
        }
      } otherwise {
        aDepth(lane) := aDepth(lane) + 1
      }
    }
    when(io.bValid(lane) && io.bReady(lane)) {
      bMemory(lane)(bCol(lane).resized)(
        bDepth(lane).resized
      ) := io.bData(lane)
      bHasData(lane) := True
      when(bCol(lane) === activeN(lane) - 1) {
        bCol(lane) := 0
        when(bDepth(lane) === activeK(lane) - 1) {
          bDone(lane) := True
        } otherwise {
          bDepth(lane) := bDepth(lane) + 1
        }
      } otherwise {
        bCol(lane) := bCol(lane) + 1
      }
    }
  }

  val arrays = Array.fill(lanes)(new SystolicArray(arrayConfig))
  for (tile <- 0 until lanes) {
    arrays(tile).io.clear :=
      (joinMode && state(0) === State.clear) ||
        (!joinMode && state(tile) === State.clear)
    for (row <- 0 until config.tileM) {
      arrays(tile).io.aLeft(row) := 0
      arrays(tile).io.aValid(row) := False
    }
    for (col <- 0 until config.tileN) {
      arrays(tile).io.bTop(col) := 0
      arrays(tile).io.bValid(col) := False
    }
  }

  when(joinMode) {
    for (tile <- 0 until lanes; row <- 0 until config.tileM) {
      val tileRow = tile / config.gridN
      val tileCol = tile % config.gridN
      if (tileCol == 0) {
        val globalRow = tileRow * config.tileM + row
        val active = state(0) === State.compute &&
          globalRow < activeM(0) &&
          (if (globalRow == 0) True else computeCycle(0) >= globalRow) &&
          computeCycle(0) < globalRow + activeK(0).resize(computeWidth)
        val depthIndex = UInt(log2Up(config.maxK max 2) bits)
        depthIndex := 0
        when(active) {
          depthIndex := (computeCycle(0) - globalRow).resized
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
        val active = state(0) === State.compute &&
          globalCol < activeN(0) &&
          (if (globalCol == 0) True else computeCycle(0) >= globalCol) &&
          computeCycle(0) < globalCol + activeK(0).resize(computeWidth)
        val depthIndex = UInt(log2Up(config.maxK max 2) bits)
        depthIndex := 0
        when(active) {
          depthIndex := (computeCycle(0) - globalCol).resized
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
  } otherwise {
    for (tile <- 0 until lanes; row <- 0 until config.tileM) {
      val active = state(tile) === State.compute &&
        row < activeM(tile) &&
        (if (row == 0) True else computeCycle(tile) >= row) &&
        computeCycle(tile) < row + activeK(tile).resize(computeWidth)
      val depthIndex = UInt(log2Up(config.maxK max 2) bits)
      depthIndex := 0
      when(active) {
        depthIndex := (computeCycle(tile) - row).resized
      }
      arrays(tile).io.aLeft(row) := aMemory(tile)(row)(depthIndex)
      arrays(tile).io.aValid(row) := active
    }
    for (tile <- 0 until lanes; col <- 0 until config.tileN) {
      val active = state(tile) === State.compute &&
        col < activeN(tile) &&
        (if (col == 0) True else computeCycle(tile) >= col) &&
        computeCycle(tile) < col + activeK(tile).resize(computeWidth)
      val depthIndex = UInt(log2Up(config.maxK max 2) bits)
      depthIndex := 0
      when(active) {
        depthIndex := (computeCycle(tile) - col).resized
      }
      arrays(tile).io.bTop(col) := bMemory(tile)(col)(depthIndex)
      arrays(tile).io.bValid(col) := active
    }
  }

  val joinedResult = Vec(
    Vec(SInt(config.accumulatorWidth bits), fullN),
    fullM
  )
  for (row <- 0 until fullM; col <- 0 until fullN) {
    val tileRow = row / config.tileM
    val tileCol = col / config.tileN
    val tile = tileRow * config.gridN + tileCol
    joinedResult(row)(col) :=
      arrays(tile).io.result(row % config.tileM)(col % config.tileN)
  }

  for (lane <- 0 until lanes) {
    io.cValid(lane) := state(lane) === State.output &&
      (if (lane == 0) True else !joinMode)
    io.cData(lane) := arrays(lane).io.result(
      outputRow(lane).resized
    )(outputCol(lane).resized)
  }
  when(joinMode) {
    io.cData(0) := joinedResult(outputRow(0).resized)(
      outputCol(0).resized
    )
  }

  def runStateMachine(lane: Int): Unit = {
    val lastComputeCycle =
      activeK(lane).resize(computeWidth) +
        activeM(lane).resize(computeWidth) +
        activeN(lane).resize(computeWidth) - 3
    switch(state(lane)) {
      is(State.load) {
        when(io.startValid(lane) && io.startReady(lane)) {
          state(lane) := State.clear
          computeCycle(lane) := 0
          outputRow(lane) := 0
          outputCol(lane) := 0
        }
      }
      is(State.clear) {
        state(lane) := State.compute
        computeCycle(lane) := 0
      }
      is(State.compute) {
        when(computeCycle(lane) === lastComputeCycle) {
          state(lane) := State.output
          outputRow(lane) := 0
          outputCol(lane) := 0
        } otherwise {
          computeCycle(lane) := computeCycle(lane) + 1
        }
      }
      is(State.output) {
        when(io.cValid(lane) && io.cReady(lane)) {
          when(outputCol(lane) === activeN(lane) - 1) {
            outputCol(lane) := 0
            when(outputRow(lane) === activeM(lane) - 1) {
              state(lane) := State.load
              clearLoadState(lane)
            } otherwise {
              outputRow(lane) := outputRow(lane) + 1
            }
          } otherwise {
            outputCol(lane) := outputCol(lane) + 1
          }
        }
      }
    }
  }

  when(joinMode) {
    runStateMachine(0)
  } otherwise {
    for (lane <- 0 until lanes)
      runStateMachine(lane)
  }
}

object TiledSystolicArrayGen {
  def main(args: Array[String]): Unit = {
    val target = if (args.nonEmpty) args(0) else "rtl"
    val tileM = if (args.length > 1) args(1).toInt else 4
    val tileN = if (args.length > 2) args(2).toInt else 4
    val gridM = if (args.length > 3) args(3).toInt else 2
    val gridN = if (args.length > 4) args(4).toInt else 2
    val maxK = if (args.length > 5) args(5).toInt else 32
    SpinalConfig(
      targetDirectory = target,
      oneFilePerComponent = true,
      defaultConfigForClockDomains = ClockDomainConfig(resetKind = SYNC)
    ).generateVerilog(
      new TiledSystolicArray(TiledSystolicArrayConfig(tileM, tileN, gridM, gridN, maxK))
    )
  }
}
