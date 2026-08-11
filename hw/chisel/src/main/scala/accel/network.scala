package accel

import chisel3._
import chisel3.util._

final case class NetworkLayer(op: Int, inC: Int, inH: Int, inW: Int, inE: Int,
  outC: Int, outH: Int, outW: Int, outE: Int, kh: Int, kw: Int, sh: Int, sw: Int,
  groups: Int, parameter: Int, weightKind: Int, weightOffset: Int,
  biasOffset: Int, shiftOffset: Int)
final case class NetworkSpec(inputCount: Int, scoreCount: Int, maxTensor: Int,
  kernelCount: Int, weightCount: Int, biasCount: Int, shiftCount: Int,
  layers: Seq[NetworkLayer], gelu: Seq[Int])

object NetworkSpec {
  def load(path: String): NetworkSpec = {
    val source = scala.io.Source.fromFile(path)
    val root = try ujson.read(source.mkString) finally source.close()
    def n(value: ujson.Value, key: String) = value(key).num.toInt
    val layers = root("layers").arr.map { value =>
      val in = value("input"); val out = value("output")
      val kernel = value("kernel"); val stride = value("stride")
      NetworkLayer(n(value,"opcode"),n(in,"c"),n(in,"h"),n(in,"w"),n(in,"elements"),
        n(out,"c"),n(out,"h"),n(out,"w"),n(out,"elements"),
        n(kernel,"h"),n(kernel,"w"),n(stride,"h"),n(stride,"w"),
        n(value,"groups"),n(value,"parameter"),n(value,"weight_kind"),
        n(value,"weight_offset"),n(value,"bias_offset"),n(value,"shift_offset"))
    }.toSeq
    val counts = root("parameter_counts")
    NetworkSpec(n(root,"input_elements"),n(root,"score_count"),n(root,"max_tensor_elements"),
      n(counts,"kernels"),n(counts,"weights"),n(counts,"biases"),n(counts,"shifts"),
      layers, root("gelu_q4_lut").arr.map(_.num.toInt).toSeq)
  }
}

/** Chisel-native schema-v1 sequential executor with a reused MAC datapath. */
class OpenAccelNetwork(spec: NetworkSpec) extends RawModule {
  val clk=IO(Input(Clock())); val reset=IO(Input(Bool())); val enable=IO(Input(Bool()))
  val param_valid=IO(Input(Bool())); val param_ready=IO(Output(Bool()))
  val param_kind=IO(Input(UInt(2.W))); val param_data=IO(Input(SInt(32.W)))
  val input_valid=IO(Input(Bool())); val input_ready=IO(Output(Bool()))
  val input_data=IO(Input(SInt(8.W))); val score_valid=IO(Output(Bool()))
  val score_ready=IO(Input(Bool())); val score_index=IO(Output(UInt(16.W)))
  val score_data=IO(Output(SInt(32.W))); val class_valid=IO(Output(Bool()))
  val class_ready=IO(Input(Bool())); val class_data=IO(Output(UInt(16.W)))

  require(spec.layers.nonEmpty && spec.scoreCount > 0 && spec.maxTensor > 0)
  private def ints(values: Seq[Int]) = VecInit(values.map(_.S(32.W)))
  private val op=ints(spec.layers.map(_.op)); private val inC=ints(spec.layers.map(_.inC))
  private val inH=ints(spec.layers.map(_.inH)); private val inW=ints(spec.layers.map(_.inW))
  private val inE=ints(spec.layers.map(_.inE)); private val outC=ints(spec.layers.map(_.outC))
  private val outH=ints(spec.layers.map(_.outH)); private val outW=ints(spec.layers.map(_.outW))
  private val outE=ints(spec.layers.map(_.outE)); private val kh=ints(spec.layers.map(_.kh))
  private val kw=ints(spec.layers.map(_.kw)); private val sh=ints(spec.layers.map(_.sh))
  private val sw=ints(spec.layers.map(_.sw)); private val groups=ints(spec.layers.map(_.groups))
  private val parameter=ints(spec.layers.map(_.parameter))
  private val weightKind=ints(spec.layers.map(_.weightKind))
  private val weightOffset=ints(spec.layers.map(_.weightOffset))
  private val biasOffset=ints(spec.layers.map(_.biasOffset))
  private val shiftOffset=ints(spec.layers.map(_.shiftOffset))
  private val gelu=VecInit(spec.gelu.map(_.S(8.W)))

  withClockAndReset(clk, reset) {
    val kernels=Mem(math.max(1,spec.kernelCount),UInt(8.W))
    val weights=Mem(math.max(1,spec.weightCount),UInt(8.W))
    val biases=Mem(math.max(1,spec.biasCount),SInt(32.W))
    val shifts=Mem(math.max(1,spec.shiftCount),UInt(6.W))
    val act0=Mem(spec.maxTensor,UInt(8.W)); val act1=Mem(spec.maxTensor,UInt(8.W))
    val logits=Mem(spec.scoreCount,SInt(32.W))
    val sInput::sLayer::sMac::sCopy::sPool::sGap::sLnSum::sLnVar::sLnOut::sScore::sClass::Nil=Enum(11)
    val state=RegInit(sInput); val kernelCount=RegInit(0.U(32.W)); val weightCount=RegInit(0.U(32.W))
    val biasCount=RegInit(0.U(32.W)); val shiftCount=RegInit(0.U(32.W)); val inputCount=RegInit(0.U(32.W))
    val layerIndex=RegInit(0.U(32.W)); val outputIndex=RegInit(0.U(32.W)); val innerIndex=RegInit(0.U(32.W))
    val sourceBank=RegInit(false.B); val accumulator=RegInit(0.S(64.W)); val sumValue=RegInit(0.S(64.W))
    val meanValue=RegInit(0.S(64.W)); val varianceValue=RegInit(0.S(64.W)); val denominator=RegInit(1.U(32.W))
    val bestScore=RegInit((-2147483648L).S(32.W)); val bestClass=RegInit(0.U(16.W))

    val full=kernelCount===spec.kernelCount.U && weightCount===spec.weightCount.U &&
      biasCount===spec.biasCount.U && shiftCount===spec.shiftCount.U
    param_ready := state===sInput && inputCount===0.U && MuxLookup(param_kind,false.B)(Seq(
      0.U->(kernelCount<spec.kernelCount.U),1.U->(weightCount<spec.weightCount.U),
      2.U->(biasCount<spec.biasCount.U),3.U->(shiftCount<spec.shiftCount.U)))
    input_ready := state===sInput && full && enable && !param_valid
    score_valid := state===sScore; score_index:=outputIndex(15,0); score_data:=logits.read(outputIndex)
    class_valid:=state===sClass; class_data:=bestClass

    val li=layerIndex
    val sourceIndex=WireDefault(0.U(32.W)); val weightIndex=WireDefault(0.U(32.W))
    val innerLimit=WireDefault(1.U(32.W)); val oc=WireDefault(0.U(32.W))
    val outRow=WireDefault(0.U(32.W)); val outCol=WireDefault(0.U(32.W))
    val groupIn=WireDefault(1.U(32.W)); val groupOut=WireDefault(1.U(32.W))
    val localChannel=WireDefault(0.U(32.W)); val kernelRow=WireDefault(0.U(32.W))
    val kernelCol=WireDefault(0.U(32.W)); val inChannel=WireDefault(0.U(32.W))
    when(op(li)===14.S) {
      innerLimit:=inE(li).asUInt; sourceIndex:=innerIndex
      weightIndex:=weightOffset(li).asUInt+outputIndex*inE(li).asUInt+innerIndex
    }.elsewhen(op(li)===1.S || op(li)===2.S || op(li)===3.S) {
      groupIn:=inC(li).asUInt/groups(li).asUInt; groupOut:=outC(li).asUInt/groups(li).asUInt
      innerLimit:=groupIn*kh(li).asUInt*kw(li).asUInt
      oc:=outputIndex/(outH(li).asUInt*outW(li).asUInt)
      outRow:=(outputIndex/outW(li).asUInt)%outH(li).asUInt; outCol:=outputIndex%outW(li).asUInt
      localChannel:=innerIndex/(kh(li).asUInt*kw(li).asUInt)
      kernelRow:=(innerIndex/kw(li).asUInt)%kh(li).asUInt; kernelCol:=innerIndex%kw(li).asUInt
      inChannel:=(oc/groupOut)*groupIn+localChannel
      sourceIndex:=inChannel*inH(li).asUInt*inW(li).asUInt+
        (outRow*sh(li).asUInt+kernelRow)*inW(li).asUInt+outCol*sw(li).asUInt+kernelCol
      weightIndex:=weightOffset(li).asUInt+oc*innerLimit+innerIndex
    }.elsewhen(op(li)===10.S || op(li)===11.S) {
      innerLimit:=4.U; oc:=outputIndex/(outH(li).asUInt*outW(li).asUInt)
      outRow:=(outputIndex/outW(li).asUInt)%outH(li).asUInt; outCol:=outputIndex%outW(li).asUInt
      sourceIndex:=oc*inH(li).asUInt*inW(li).asUInt+
        (outRow*2.U+innerIndex/2.U)*inW(li).asUInt+outCol*2.U+innerIndex%2.U
    }.elsewhen(op(li)===12.S) {
      innerLimit:=inH(li).asUInt*inW(li).asUInt; sourceIndex:=outputIndex*innerLimit+innerIndex
    }.otherwise { sourceIndex:=outputIndex }
    val source=Mux(sourceBank,act1.read(sourceIndex),act0.read(sourceIndex)).asSInt
    val sourceInner=Mux(sourceBank,act1.read(innerIndex),act0.read(innerIndex)).asSInt
    val selectedWeight=Mux(weightKind(li)===0.S,kernels.read(weightIndex),weights.read(weightIndex)).asSInt

    def writeDest(address: UInt, value: SInt): Unit = {
      when(sourceBank){act0.write(address,value.asUInt)}.otherwise{act1.write(address,value.asUInt)}
    }
    def roundDiv(value:SInt, divisor:UInt):SInt = {
      val mag=Mux(value<0.S,-value,value); Mux(value<0.S,-((mag+divisor.zext/2.S)/divisor.zext),
        (mag+divisor.zext/2.S)/divisor.zext)
    }
    def sat8(value:SInt):SInt = Mux(value>127.S,127.S(8.W),Mux(value<(-128).S,(-128).S(8.W),value(7,0).asSInt))
    def integerSqrt(value:UInt):UInt = {
      var root=0.U(32.W)
      for(bit<-31 to 0 by -1){val trial=root|(1.U(32.W)<<bit); root=Mux(trial*trial<=value,trial,root)}
      root
    }
    def advance():Unit = {
      sourceBank := !sourceBank; outputIndex:=0.U; innerIndex:=0.U; accumulator:=0.S
      when(layerIndex===(spec.layers.size-1).U){state:=sScore; bestScore:=(-2147483648L).S; bestClass:=0.U}
        .otherwise{layerIndex:=layerIndex+1.U; state:=sLayer}
    }

    when(state===sInput){
      when(param_valid&&param_ready){switch(param_kind){
        is(0.U){kernels.write(kernelCount,param_data(7,0));kernelCount:=kernelCount+1.U}
        is(1.U){weights.write(weightCount,param_data(7,0));weightCount:=weightCount+1.U}
        is(2.U){biases.write(biasCount,param_data);biasCount:=biasCount+1.U}
        is(3.U){shifts.write(shiftCount,param_data(5,0).asUInt);shiftCount:=shiftCount+1.U}
      }}.elsewhen(input_valid&&input_ready){act0.write(inputCount,input_data.asUInt)
        when(inputCount===(spec.inputCount-1).U){inputCount:=0.U;layerIndex:=0.U;outputIndex:=0.U;innerIndex:=0.U;sourceBank:=false.B;state:=sLayer}
          .otherwise{inputCount:=inputCount+1.U}}
    }.elsewhen(state===sLayer){
      outputIndex:=0.U;innerIndex:=0.U;accumulator:=0.S;sumValue:=0.S;varianceValue:=0.S
      when(op(li)===1.S||op(li)===2.S||op(li)===3.S||op(li)===14.S){accumulator:=biases.read(biasOffset(li).asUInt);state:=sMac}
        .elsewhen(op(li)===10.S||op(li)===11.S){state:=sPool}
        .elsewhen(op(li)===12.S){state:=sGap}.elsewhen(op(li)===15.S){state:=sLnSum}.otherwise{state:=sCopy}
    }.elsewhen(state===sMac){
      val next=accumulator+source*selectedWeight
      when(innerIndex===innerLimit-1.U){
        val divisor=(1.U(64.W)<<shifts.read(shiftOffset(li).asUInt))(63,0)
        val transformed=Mux(shiftOffset(li)>=0.S,roundDiv(next,divisor),next)
        when(layerIndex===(spec.layers.size-1).U){logits.write(outputIndex,transformed(31,0).asSInt)}
          .otherwise{writeDest(outputIndex,sat8(transformed))}
        innerIndex:=0.U
        when(outputIndex===outE(li).asUInt-1.U){advance()}.otherwise{
          outputIndex:=outputIndex+1.U
          val nextBias=Mux(op(li)===14.S,outputIndex+1.U,
            (outputIndex+1.U)/(outH(li).asUInt*outW(li).asUInt))
          accumulator:=biases.read(biasOffset(li).asUInt+nextBias)
        }
      }.otherwise{accumulator:=next;innerIndex:=innerIndex+1.U}
    }.elsewhen(state===sCopy){
      val hardGate=Mux(source.asSInt+48.S<0.S,0.S,Mux(source.asSInt+48.S>96.S,96.S,source.asSInt+48.S))
      val transformed=MuxLookup(op(li).asUInt,source)(Seq(
        5.U->Mux(source<0.S,0.S,source),
        6.U->Mux(source<0.S,0.S,Mux(source>parameter(li),parameter(li)(7,0).asSInt,source)),
        7.U->Mux(source<0.S,sat8(roundDiv(source*parameter(li),128.U)),source),
        8.U->sat8(roundDiv(source*hardGate,96.U)),
        9.U->gelu((source.asSInt+128.S).asUInt)))
      writeDest(outputIndex,transformed)
      when(outputIndex===outE(li).asUInt-1.U){advance()}.otherwise{outputIndex:=outputIndex+1.U}
    }.elsewhen(state===sPool){
      val next=Mux(op(li)===10.S,Mux(innerIndex===0.U||source>accumulator,source,accumulator),accumulator+source)
      when(innerIndex===3.U){writeDest(outputIndex,sat8(Mux(op(li)===11.S,roundDiv(next,4.U),next)));innerIndex:=0.U;accumulator:=0.S
        when(outputIndex===outE(li).asUInt-1.U){advance()}.otherwise{outputIndex:=outputIndex+1.U}}
        .otherwise{accumulator:=next;innerIndex:=innerIndex+1.U}
    }.elsewhen(state===sGap){val next=accumulator+source
      when(innerIndex===innerLimit-1.U){writeDest(outputIndex,sat8(roundDiv(next,innerLimit)));innerIndex:=0.U;accumulator:=0.S
        when(outputIndex===outE(li).asUInt-1.U){advance()}.otherwise{outputIndex:=outputIndex+1.U}}
        .otherwise{accumulator:=next;innerIndex:=innerIndex+1.U}
    }.elsewhen(state===sLnSum){val next=sumValue+sourceInner
      when(innerIndex===inE(li).asUInt-1.U){meanValue:=next/inE(li);innerIndex:=0.U;varianceValue:=0.S;state:=sLnVar}
        .otherwise{sumValue:=next;innerIndex:=innerIndex+1.U}
    }.elsewhen(state===sLnVar){val diff=sourceInner-meanValue;val next=varianceValue+diff*diff
      when(innerIndex===inE(li).asUInt-1.U){val root=integerSqrt((next/inE(li)).asUInt);denominator:=Mux(root===0.U,1.U,root);innerIndex:=0.U;outputIndex:=0.U;state:=sLnOut}
        .otherwise{varianceValue:=next;innerIndex:=innerIndex+1.U}
    }.elsewhen(state===sLnOut){val diff=source-meanValue;writeDest(outputIndex,sat8(diff*parameter(li)/denominator.zext))
      when(outputIndex===outE(li).asUInt-1.U){advance()}.otherwise{outputIndex:=outputIndex+1.U}
    }.elsewhen(state===sScore){when(score_ready){when(logits.read(outputIndex)>bestScore){bestScore:=logits.read(outputIndex);bestClass:=outputIndex(15,0)}
      when(outputIndex===(spec.scoreCount-1).U){when(logits.read(outputIndex)>bestScore){bestClass:=outputIndex(15,0)};state:=sClass}
        .otherwise{outputIndex:=outputIndex+1.U}}
    }.elsewhen(state===sClass){when(class_ready){state:=sInput;inputCount:=0.U}}
  }
}

object OpenAccelNetworkElaborate {
  def main(args:Array[String]):Unit={
    require(args.length>=2,"usage: OpenAccelNetworkElaborate target-dir network-ir.json")
    val spec=NetworkSpec.load(args(1))
    _root_.circt.stage.ChiselStage.emitSystemVerilogFile(new OpenAccelNetwork(spec),
      Array("--target-dir",args(0)),Array("--disable-all-randomization"))
  }
}
