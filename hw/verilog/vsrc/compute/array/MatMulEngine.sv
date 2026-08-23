// Blocked int8 matrix engine used by generated network schedulers.
module MatMulEngine #(
 parameter ROWS=4,parameter COLS=4,parameter MAX_K=32
)(input wire clk,input wire reset,
 input wire cfg_valid,output wire cfg_ready,input wire [3:0] cfg_m,input wire [3:0] cfg_n,input wire [6:0] cfg_k,
 input wire a_valid,output wire a_ready,input wire signed [7:0] a_data,
 input wire b_valid,output wire b_ready,input wire signed [7:0] b_data,
 input wire start_valid,output wire start_ready,
 output wire c_valid,input wire c_ready,output wire signed [31:0] c_data);
 localparam LOAD=0,CLEAR=1,RUN=2,OUTPUT=3;integer state,a_count,b_count,cycle,out_count,row,col,kindex;reg [3:0] active_m,active_n;reg [6:0] active_k;reg signed [7:0] a_mem[0:ROWS*MAX_K-1];reg signed [7:0] b_mem[0:MAX_K*COLS-1];
 wire signed [7:0] a_left[0:ROWS-1];wire signed [7:0] b_top[0:COLS-1];wire a_lane_valid[0:ROWS-1];wire b_lane_valid[0:COLS-1];wire signed [31:0] result[0:ROWS-1][0:COLS-1];wire signed [7:0] unused_a[0:ROWS-1];wire signed [7:0] unused_b[0:COLS-1];wire unused_av[0:ROWS-1];wire unused_bv[0:COLS-1];
 genvar r,c;generate for(r=0;r<ROWS;r=r+1)begin assign a_lane_valid[r]=state==RUN&&r<active_m&&cycle>=r&&cycle-r<active_k;assign a_left[r]=a_lane_valid[r]?a_mem[r*MAX_K+cycle-r]:0;end for(c=0;c<COLS;c=c+1)begin assign b_lane_valid[c]=state==RUN&&c<active_n&&cycle>=c&&cycle-c<active_k;assign b_top[c]=b_lane_valid[c]?b_mem[(cycle-c)*COLS+c]:0;end endgenerate
 SystolicArray #(.ROWS(ROWS),.COLS(COLS),.EXPORT_BOUNDARY(0)) array(.clk(clk),.reset(reset),.clear(state==CLEAR),.a_left(a_left),.a_valid(a_lane_valid),.b_top(b_top),.b_valid(b_lane_valid),.a_right(unused_a),.a_valid_right(unused_av),.b_bottom(unused_b),.b_valid_bottom(unused_bv),.result(result));
 assign cfg_ready=state==LOAD&&a_count==0&&b_count==0&&cfg_m>0&&cfg_m<=ROWS&&cfg_n>0&&cfg_n<=COLS&&cfg_k>0&&cfg_k<=MAX_K;assign a_ready=state==LOAD&&active_k!=0&&a_count<active_m*active_k&&!cfg_valid;assign b_ready=state==LOAD&&active_k!=0&&b_count<active_k*active_n&&!cfg_valid;assign start_ready=state==LOAD&&a_count==active_m*active_k&&b_count==active_k*active_n;assign c_valid=state==OUTPUT;assign c_data=result[out_count/active_n][out_count%active_n];
 always @(posedge clk)if(reset)begin state<=LOAD;a_count<=0;b_count<=0;active_m<=0;active_n<=0;active_k<=0;cycle<=0;out_count<=0;end else case(state)
 LOAD:begin if(cfg_valid&&cfg_ready)begin active_m<=cfg_m;active_n<=cfg_n;active_k<=cfg_k;end else begin if(a_valid&&a_ready)begin a_mem[(a_count/active_k)*MAX_K+a_count%active_k]<=a_data;a_count<=a_count+1;end if(b_valid&&b_ready)begin b_mem[(b_count/active_n)*COLS+b_count%active_n]<=b_data;b_count<=b_count+1;end if(start_valid&&start_ready)state<=CLEAR;end end
 CLEAR:begin cycle<=0;state<=RUN;end RUN:if(cycle==active_k+active_m+active_n-3)begin out_count<=0;state<=OUTPUT;end else cycle<=cycle+1;
 OUTPUT:if(c_ready)if(out_count==active_m*active_n-1)begin state<=LOAD;a_count<=0;b_count<=0;end else out_count<=out_count+1;endcase
endmodule
