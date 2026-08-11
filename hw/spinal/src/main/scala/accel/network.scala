package accel

import spinal.core._

final case class NetworkLayer(op:Int,inC:Int,inH:Int,inW:Int,inE:Int,
  outC:Int,outH:Int,outW:Int,outE:Int,kh:Int,kw:Int,sh:Int,sw:Int,
  groups:Int,parameter:Int,weightKind:Int,weightOffset:Int,biasOffset:Int,shiftOffset:Int)
final case class NetworkSpec(inputCount:Int,scoreCount:Int,maxTensor:Int,
  kernelCount:Int,weightCount:Int,biasCount:Int,shiftCount:Int,
  layers:Seq[NetworkLayer],gelu:Seq[Int])

object NetworkSpec {
  def load(path:String):NetworkSpec={
    val source=scala.io.Source.fromFile(path)
    val root=try ujson.read(source.mkString) finally source.close()
    def n(value:ujson.Value,key:String)=value(key).num.toInt
    val layers=root("layers").arr.map{value=>
      val in=value("input");val out=value("output");val kernel=value("kernel");val stride=value("stride")
      NetworkLayer(n(value,"opcode"),n(in,"c"),n(in,"h"),n(in,"w"),n(in,"elements"),
        n(out,"c"),n(out,"h"),n(out,"w"),n(out,"elements"),n(kernel,"h"),n(kernel,"w"),
        n(stride,"h"),n(stride,"w"),n(value,"groups"),n(value,"parameter"),
        n(value,"weight_kind"),n(value,"weight_offset"),n(value,"bias_offset"),n(value,"shift_offset"))
    }
    val counts=root("parameter_counts")
    NetworkSpec(n(root,"input_elements"),n(root,"score_count"),n(root,"max_tensor_elements"),
      n(counts,"kernels"),n(counts,"weights"),n(counts,"biases"),n(counts,"shifts"),
      layers,root("gelu_q4_lut").arr.map(_.num.toInt))
  }
}

/** SpinalHDL-native schema-v1 sequential executor with one reused MAC. */
class OpenAccelNetwork(spec:NetworkSpec) extends Component {
  require(spec.layers.nonEmpty && spec.scoreCount>0 && spec.maxTensor>0)
  val io=new Bundle{
    val enable=in Bool();val paramValid=in Bool();val paramReady=out Bool()
    val paramKind=in UInt(2 bits);val paramData=in SInt(32 bits)
    val inputValid=in Bool();val inputReady=out Bool();val inputData=in SInt(8 bits)
    val scoreValid=out Bool();val scoreReady=in Bool();val scoreIndex=out UInt(16 bits);val scoreData=out SInt(32 bits)
    val classValid=out Bool();val classReady=in Bool();val classData=out UInt(16 bits)
  }
  noIoPrefix()
  io.paramValid.setName("param_valid");io.paramReady.setName("param_ready");io.paramKind.setName("param_kind");io.paramData.setName("param_data")
  io.inputValid.setName("input_valid");io.inputReady.setName("input_ready");io.inputData.setName("input_data")
  io.scoreValid.setName("score_valid");io.scoreReady.setName("score_ready");io.scoreIndex.setName("score_index");io.scoreData.setName("score_data")
  io.classValid.setName("class_valid");io.classReady.setName("class_ready");io.classData.setName("class_data")

  def intVec(values:Seq[Int])=Vec(values.map(v=>S(v,32 bits)))
  val op=intVec(spec.layers.map(_.op));val inC=intVec(spec.layers.map(_.inC));val inH=intVec(spec.layers.map(_.inH))
  val inW=intVec(spec.layers.map(_.inW));val inE=intVec(spec.layers.map(_.inE));val outC=intVec(spec.layers.map(_.outC))
  val outH=intVec(spec.layers.map(_.outH));val outW=intVec(spec.layers.map(_.outW));val outE=intVec(spec.layers.map(_.outE))
  val kh=intVec(spec.layers.map(_.kh));val kw=intVec(spec.layers.map(_.kw));val sh=intVec(spec.layers.map(_.sh));val sw=intVec(spec.layers.map(_.sw))
  val groups=intVec(spec.layers.map(_.groups));val parameter=intVec(spec.layers.map(_.parameter));val weightKind=intVec(spec.layers.map(_.weightKind))
  val weightOffset=intVec(spec.layers.map(_.weightOffset));val biasOffset=intVec(spec.layers.map(_.biasOffset));val shiftOffset=intVec(spec.layers.map(_.shiftOffset))
  val gelu=Vec(spec.gelu.map(v=>S(v,8 bits)))

  val kernels=Mem(SInt(8 bits),math.max(1,spec.kernelCount));val weights=Mem(SInt(8 bits),math.max(1,spec.weightCount))
  val biases=Mem(SInt(32 bits),math.max(1,spec.biasCount));val shifts=Mem(UInt(6 bits),math.max(1,spec.shiftCount))
  val act0=Mem(SInt(8 bits),spec.maxTensor);val act1=Mem(SInt(8 bits),spec.maxTensor);val logits=Mem(SInt(32 bits),spec.scoreCount)
  object State extends SpinalEnum{val input,layer,mac,copy,pool,gap,lnSum,lnVar,lnOut,score,clazz=newElement()}
  val state=Reg(State()) init(State.input);val kernelCount=Reg(UInt(32 bits)) init(0);val weightCount=Reg(UInt(32 bits)) init(0)
  val biasCount=Reg(UInt(32 bits)) init(0);val shiftCount=Reg(UInt(32 bits)) init(0);val inputCount=Reg(UInt(32 bits)) init(0)
  val layerIndex=Reg(UInt(32 bits)) init(0);val outputIndex=Reg(UInt(32 bits)) init(0);val innerIndex=Reg(UInt(32 bits)) init(0)
  val sourceBank=Reg(Bool()) init(False);val accumulator=Reg(SInt(64 bits)) init(0);val sumValue=Reg(SInt(64 bits)) init(0)
  val meanValue=Reg(SInt(64 bits)) init(0);val varianceValue=Reg(SInt(64 bits)) init(0);val denominator=Reg(UInt(32 bits)) init(1)
  val bestScore=Reg(SInt(32 bits)) init(S(-2147483648L,32 bits));val bestClass=Reg(UInt(16 bits)) init(0)
  val li=layerIndex.resize(log2Up(spec.layers.size))
  val full=kernelCount===spec.kernelCount && weightCount===spec.weightCount && biasCount===spec.biasCount && shiftCount===spec.shiftCount
  io.paramReady:=state===State.input && inputCount===0 &&
    ((io.paramKind===0 && kernelCount<spec.kernelCount)||(io.paramKind===1 && weightCount<spec.weightCount)||
     (io.paramKind===2 && biasCount<spec.biasCount)||(io.paramKind===3 && shiftCount<spec.shiftCount))
  io.inputReady:=state===State.input && full && io.enable && !io.paramValid
  io.scoreValid:=state===State.score;io.scoreIndex:=outputIndex.resize(16);io.scoreData:=logits.readAsync(outputIndex.resized)
  io.classValid:=state===State.clazz;io.classData:=bestClass

  val sourceIndex=UInt(32 bits);val weightIndex=UInt(32 bits);val innerLimit=UInt(32 bits);val oc=UInt(32 bits)
  val outRow=UInt(32 bits);val outCol=UInt(32 bits);val groupIn=UInt(32 bits);val groupOut=UInt(32 bits)
  val localChannel=UInt(32 bits);val kernelRow=UInt(32 bits);val kernelCol=UInt(32 bits);val inChannel=UInt(32 bits)
  sourceIndex:=0;weightIndex:=0;innerLimit:=1;oc:=0;outRow:=0;outCol:=0;groupIn:=1;groupOut:=1
  localChannel:=0;kernelRow:=0;kernelCol:=0;inChannel:=0
  when(op(li)===14){innerLimit:=inE(li).asUInt;sourceIndex:=innerIndex;weightIndex:=(weightOffset(li).asUInt+outputIndex*inE(li).asUInt+innerIndex).resize(32)}
  .elsewhen(op(li)===1||op(li)===2||op(li)===3){
    groupIn:=(inC(li).asUInt/groups(li).asUInt).resize(32);groupOut:=(outC(li).asUInt/groups(li).asUInt).resize(32)
    innerLimit:=(groupIn*kh(li).asUInt*kw(li).asUInt).resize(32);oc:=(outputIndex/(outH(li).asUInt*outW(li).asUInt)).resize(32)
    outRow:=((outputIndex/outW(li).asUInt)%outH(li).asUInt).resize(32);outCol:=(outputIndex%outW(li).asUInt).resize(32)
    localChannel:=(innerIndex/(kh(li).asUInt*kw(li).asUInt)).resize(32);kernelRow:=((innerIndex/kw(li).asUInt)%kh(li).asUInt).resize(32)
    kernelCol:=(innerIndex%kw(li).asUInt).resize(32);inChannel:=((oc/groupOut)*groupIn+localChannel).resize(32)
    sourceIndex:=(inChannel*inH(li).asUInt*inW(li).asUInt+(outRow*sh(li).asUInt+kernelRow)*inW(li).asUInt+outCol*sw(li).asUInt+kernelCol).resize(32)
    weightIndex:=(weightOffset(li).asUInt+oc*innerLimit+innerIndex).resize(32)
  }.elsewhen(op(li)===10||op(li)===11){
    innerLimit:=4;oc:=(outputIndex/(outH(li).asUInt*outW(li).asUInt)).resize(32);outRow:=((outputIndex/outW(li).asUInt)%outH(li).asUInt).resize(32)
    outCol:=(outputIndex%outW(li).asUInt).resize(32);sourceIndex:=(oc*inH(li).asUInt*inW(li).asUInt+(outRow*2+innerIndex/2)*inW(li).asUInt+outCol*2+innerIndex%2).resize(32)
  }.elsewhen(op(li)===12){innerLimit:=(inH(li).asUInt*inW(li).asUInt).resize(32);sourceIndex:=(outputIndex*innerLimit+innerIndex).resize(32)}
  .otherwise{sourceIndex:=outputIndex}
  val source=Mux(sourceBank,act1.readAsync(sourceIndex.resized),act0.readAsync(sourceIndex.resized))
  val sourceInner=Mux(sourceBank,act1.readAsync(innerIndex.resized),act0.readAsync(innerIndex.resized))
  val selectedWeight=Mux(weightKind(li)===0,kernels.readAsync(weightIndex.resized),weights.readAsync(weightIndex.resized))

  def writeDest(address:UInt,value:SInt):Unit={when(sourceBank){act0.write(address.resized,value.resize(8))}otherwise{act1.write(address.resized,value.resize(8))}}
  def roundDiv(value:SInt,divisor:UInt):SInt={val magnitude=Mux(value<0,-value,value);Mux(value<0,-((magnitude+divisor.asSInt/2)/divisor.asSInt),(magnitude+divisor.asSInt/2)/divisor.asSInt).resize(64)}
  def sat8(value:SInt):SInt=Mux(value>127,S(127,8 bits),Mux(value< -128,S(-128,8 bits),value.resize(8)))
  def integerSqrt(value:UInt):UInt={var root=U(0,32 bits);for(bit<-31 to 0 by -1){val trial=root|(U(1,32 bits)|<<bit);root=Mux((trial*trial).resize(64)<=value.resize(64),trial,root)};root}
  def advance():Unit={sourceBank := !sourceBank;outputIndex:=0;innerIndex:=0;accumulator:=0
    when(layerIndex===spec.layers.size-1){state:=State.score;bestScore:=S(-2147483648L,32 bits);bestClass:=0} otherwise {
      layerIndex:=layerIndex+1;state:=State.layer}}

  switch(state){
    is(State.input){when(io.paramValid&&io.paramReady){switch(io.paramKind){
      is(U(0)){kernels.write(kernelCount.resized,io.paramData.resize(8));kernelCount:=kernelCount+1}
      is(U(1)){weights.write(weightCount.resized,io.paramData.resize(8));weightCount:=weightCount+1}
      is(U(2)){biases.write(biasCount.resized,io.paramData);biasCount:=biasCount+1}
      is(U(3)){shifts.write(shiftCount.resized,io.paramData.resize(6).asUInt);shiftCount:=shiftCount+1}}}
      .elsewhen(io.inputValid&&io.inputReady){act0.write(inputCount.resized,io.inputData);when(inputCount===spec.inputCount-1){inputCount:=0;layerIndex:=0;outputIndex:=0;innerIndex:=0;sourceBank:=False;state:=State.layer}otherwise{inputCount:=inputCount+1}}}
    is(State.layer){outputIndex:=0;innerIndex:=0;accumulator:=0;sumValue:=0;varianceValue:=0
      when(op(li)===1||op(li)===2||op(li)===3||op(li)===14){accumulator:=biases.readAsync(biasOffset(li).asUInt.resized).resize(64);state:=State.mac}
      .elsewhen(op(li)===10||op(li)===11){state:=State.pool}.elsewhen(op(li)===12){state:=State.gap}.elsewhen(op(li)===15){state:=State.lnSum}.otherwise{state:=State.copy}}
    is(State.mac){val next=(accumulator+source*selectedWeight).resize(64);when(innerIndex===innerLimit-1){
      val shiftValue=shifts.readAsync(shiftOffset(li).asUInt.resized);val divisor=(U(1,64 bits)|<<shiftValue).resize(64);val transformed=Mux(shiftOffset(li)<0,next,Mux(shiftValue===63,S(0,64 bits),roundDiv(next,divisor)))
      when(layerIndex===spec.layers.size-1){logits.write(outputIndex.resized,transformed.resize(32))}otherwise{writeDest(outputIndex,sat8(transformed))};innerIndex:=0
      when(outputIndex===outE(li).asUInt-1){advance()}otherwise{outputIndex:=outputIndex+1;val nextBias=Mux(op(li)===14,outputIndex+1,(outputIndex+1)/(outH(li).asUInt*outW(li).asUInt));accumulator:=biases.readAsync((biasOffset(li).asUInt+nextBias).resized).resize(64)}}otherwise{accumulator:=next;innerIndex:=innerIndex+1}}
    is(State.copy){val gate=Mux(source+48<0,S(0,64 bits),Mux(source+48>96,S(96,64 bits),(source+48).resize(64)));val transformed=SInt(8 bits);transformed:=source
      switch(op(li)){is(S(5)){transformed:=Mux(source<0,S(0,8 bits),source)};is(S(6)){transformed:=Mux(source<0,S(0,8 bits),Mux(source>parameter(li),parameter(li).resize(8),source))};is(S(7)){transformed:=Mux(source<0,sat8(roundDiv((source*parameter(li)).resize(64),U(128,64 bits))),source)};is(S(8)){transformed:=sat8(roundDiv((source*gate).resize(64),U(96,64 bits)))};is(S(9)){transformed:=gelu((source.resize(9)+128).asUInt.resize(8))}}
      writeDest(outputIndex,transformed);when(outputIndex===outE(li).asUInt-1){advance()}otherwise{outputIndex:=outputIndex+1}}
    is(State.pool){val next=Mux(op(li)===10,Mux(innerIndex===0||source>accumulator,source.resize(64),accumulator),(accumulator+source).resize(64));when(innerIndex===3){writeDest(outputIndex,sat8(Mux(op(li)===11,roundDiv(next,U(4,64 bits)),next)));innerIndex:=0;accumulator:=0;when(outputIndex===outE(li).asUInt-1){advance()}otherwise{outputIndex:=outputIndex+1}}otherwise{accumulator:=next;innerIndex:=innerIndex+1}}
    is(State.gap){val next=(accumulator+source).resize(64);when(innerIndex===innerLimit-1){writeDest(outputIndex,sat8(roundDiv(next,innerLimit.resize(64))));innerIndex:=0;accumulator:=0;when(outputIndex===outE(li).asUInt-1){advance()}otherwise{outputIndex:=outputIndex+1}}otherwise{accumulator:=next;innerIndex:=innerIndex+1}}
    is(State.lnSum){val next=(sumValue+sourceInner).resize(64);when(innerIndex===inE(li).asUInt-1){meanValue:=(next/inE(li)).resize(64);innerIndex:=0;varianceValue:=0;state:=State.lnVar}otherwise{sumValue:=next;innerIndex:=innerIndex+1}}
    is(State.lnVar){val diff=(sourceInner-meanValue).resize(64);val next=(varianceValue+diff*diff).resize(64);when(innerIndex===inE(li).asUInt-1){val root=integerSqrt((next/inE(li)).asUInt);denominator:=Mux(root===0,U(1,32 bits),root);innerIndex:=0;outputIndex:=0;state:=State.lnOut}otherwise{varianceValue:=next;innerIndex:=innerIndex+1}}
    is(State.lnOut){val diff=(source-meanValue).resize(64);writeDest(outputIndex,sat8((diff*parameter(li)/denominator.asSInt).resize(64)));when(outputIndex===outE(li).asUInt-1){advance()}otherwise{outputIndex:=outputIndex+1}}
    is(State.score){when(io.scoreReady){val current=logits.readAsync(outputIndex.resized);when(current>bestScore){bestScore:=current;bestClass:=outputIndex.resize(16)};when(outputIndex===spec.scoreCount-1){when(current>bestScore){bestClass:=outputIndex.resize(16)};state:=State.clazz}otherwise{outputIndex:=outputIndex+1}}}
    is(State.clazz){when(io.classReady){state:=State.input;inputCount:=0}}
  }
}

object OpenAccelNetworkGen{
  def main(args:Array[String]):Unit={require(args.length>=2,"usage: OpenAccelNetworkGen target-dir network-ir.json");val spec=NetworkSpec.load(args(1));SpinalConfig(targetDirectory=args(0),oneFilePerComponent=true).generateVerilog(new OpenAccelNetwork(spec))}
}
