package systolic_array

import compute.array._
import spinal.core.sim._

object TiledSystolicArrayTest {
  private def testPE(): Unit = {
    val config = SystolicConfig()
    SimConfig.withVerilator.compile(new SystolicPE(config)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.clockDomain.assertReset()
      dut.clockDomain.waitSampling(2)
      dut.clockDomain.deassertReset()

      dut.io.clear #= true
      dut.io.aIn #= 0
      dut.io.bIn #= 0
      dut.io.aValidIn #= false
      dut.io.bValidIn #= false
      dut.clockDomain.waitSampling()
      dut.io.clear #= false

      dut.io.aIn #= 7
      dut.io.bIn #= -3
      dut.io.aValidIn #= true
      dut.io.bValidIn #= true
      dut.clockDomain.waitSampling()
      sleep(1)
      assert(dut.io.accumulator.toLong == -21)
      assert(dut.io.aOut.toLong == 7)
      assert(dut.io.bOut.toLong == -3)

      dut.io.aIn #= 100
      dut.io.bIn #= 100
      dut.io.aValidIn #= true
      dut.io.bValidIn #= false
      dut.clockDomain.waitSampling()
      sleep(1)
      assert(dut.io.accumulator.toLong == -21)

      dut.io.clear #= true
      dut.clockDomain.waitSampling()
      sleep(1)
      assert(dut.io.accumulator.toLong == 0)
      assert(!dut.io.aValidOut.toBoolean)
      assert(!dut.io.bValidOut.toBoolean)
    }
  }

  private def testArray(
      physicalRows: Int,
      physicalCols: Int,
      physicalDepth: Int,
      activeRows: Int,
      activeCols: Int,
      activeDepth: Int
  ): Unit = {
    val config = SystolicConfig(
      rows = physicalRows,
      cols = physicalCols,
      depth = physicalDepth
    )
    val a = Array.tabulate(activeRows, activeDepth) { (row, depth) =>
      ((row * 11 + depth * 7 + 3) % 31) - 15
    }
    val b = Array.tabulate(activeDepth, activeCols) { (depth, col) =>
      ((depth * 13 + col * 5 + 1) % 29) - 14
    }
    val expected = Array.ofDim[Int](activeRows, activeCols)
    for {
      row <- 0 until activeRows
      col <- 0 until activeCols
      depth <- 0 until activeDepth
    } expected(row)(col) += a(row)(depth) * b(depth)(col)

    SimConfig.withVerilator.compile(new SystolicArray(config)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.clockDomain.assertReset()
      dut.clockDomain.waitSampling(2)
      dut.clockDomain.deassertReset()

      dut.io.clear #= true
      for (row <- 0 until physicalRows) {
        dut.io.aLeft(row) #= 0
        dut.io.aValid(row) #= false
      }
      for (col <- 0 until physicalCols) {
        dut.io.bTop(col) #= 0
        dut.io.bValid(col) #= false
      }
      dut.clockDomain.waitSampling()
      dut.io.clear #= false

      val finalCycle = activeDepth + activeRows + activeCols - 3
      for (cycle <- 0 to finalCycle) {
        for (row <- 0 until physicalRows) {
          val depth = cycle - row
          val active = row < activeRows &&
            depth >= 0 && depth < activeDepth
          dut.io.aValid(row) #= active
          dut.io.aLeft(row) #= (if (active) a(row)(depth) else 0)
        }
        for (col <- 0 until physicalCols) {
          val depth = cycle - col
          val active = col < activeCols &&
            depth >= 0 && depth < activeDepth
          dut.io.bValid(col) #= active
          dut.io.bTop(col) #= (if (active) b(depth)(col) else 0)
        }
        dut.clockDomain.waitSampling()
      }
      sleep(1)

      for (row <- 0 until physicalRows; col <- 0 until physicalCols) {
        val wanted =
          if (row < activeRows && col < activeCols) expected(row)(col) else 0
        assert(
          dut.io.result(row)(col).toLong == wanted,
          s"array mismatch at ($row,$col): physical " +
            s"${physicalRows}x${physicalCols}x${physicalDepth}, active " +
            s"${activeRows}x${activeCols}x${activeDepth}"
        )
      }
    }
  }

  private def testBoundaryExport(enabled: Boolean): Unit = {
    val config = SystolicConfig(
      rows = 2,
      cols = 2,
      depth = 2,
      exportBoundary = enabled
    )
    SimConfig.withVerilator.compile(new SystolicArray(config)).doSim { dut =>
      dut.clockDomain.forkStimulus(10)
      dut.clockDomain.assertReset()
      dut.clockDomain.waitSampling(2)
      dut.clockDomain.deassertReset()
      dut.io.clear #= true
      for (index <- 0 until 2) {
        dut.io.aLeft(index) #= 0
        dut.io.aValid(index) #= false
        dut.io.bTop(index) #= 0
        dut.io.bValid(index) #= false
      }
      dut.clockDomain.waitSampling()
      dut.io.clear #= false

      dut.io.aLeft(0) #= 37
      dut.io.aValid(0) #= true
      dut.io.bTop(1) #= -12
      dut.io.bValid(1) #= true
      dut.clockDomain.waitSampling(2)
      sleep(1)

      if (enabled) {
        assert(dut.io.aRight(0).toLong == 37)
        assert(dut.io.aValidRight(0).toBoolean)
        assert(dut.io.bBottom(1).toLong == -12)
        assert(dut.io.bValidBottom(1).toBoolean)
      } else {
        for (index <- 0 until 2) {
          assert(dut.io.aRight(index).toLong == 0)
          assert(!dut.io.aValidRight(index).toBoolean)
          assert(dut.io.bBottom(index).toLong == 0)
          assert(!dut.io.bValidBottom(index).toBoolean)
        }
      }
    }
  }

  def main(args: Array[String]): Unit = {
    testPE()
    testBoundaryExport(false)
    testBoundaryExport(true)
    testArray(4, 6, 5, 3, 4, 2)
    testArray(8, 12, 6, 4, 6, 6)
    println("Spinal TiledSystolicArray PE/array boundary and dynamic-region tests: PASS")
  }
}
