circuit demo1 :
  module demo1 :
    input clock : Clock
    input reset : UInt<1>
    output io_led : UInt<1>

    reg cntReg : UInt<32>, clock with :
      reset => (UInt<1>("h0"), cntReg) @[demo1.scala 13:23]
    reg blkReg : UInt<1>, clock with :
      reset => (UInt<1>("h0"), blkReg) @[demo1.scala 14:23]
    node _cntReg_T = add(cntReg, UInt<1>("h1")) @[demo1.scala 16:20]
    node _cntReg_T_1 = tail(_cntReg_T, 1) @[demo1.scala 16:20]
    node _T = eq(cntReg, UInt<16>("hc34f")) @[demo1.scala 17:15]
    node _blkReg_T = not(blkReg) @[demo1.scala 19:15]
    node _GEN_0 = mux(_T, UInt<1>("h0"), _cntReg_T_1) @[demo1.scala 16:10 17:28 18:12]
    node _GEN_1 = mux(_T, _blkReg_T, blkReg) @[demo1.scala 17:28 19:12 14:23]
    io_led <= blkReg @[demo1.scala 22:10]
    cntReg <= mux(reset, UInt<32>("h0"), _GEN_0) @[demo1.scala 13:{23,23}]
    blkReg <= mux(reset, UInt<1>("h0"), _GEN_1) @[demo1.scala 14:{23,23}]
