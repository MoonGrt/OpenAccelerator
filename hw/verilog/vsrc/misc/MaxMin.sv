module LeNet5Max (
  input  wire signed [31:0] best_score,
  input  wire signed [31:0] candidate_score,
  input  wire [3:0]         best_class,
  input  wire [3:0]         candidate_class,
  output wire signed [31:0] selected_score,
  output wire [3:0]         selected_class
);
  wire take = candidate_score > best_score;
  assign selected_score = take ? candidate_score : best_score;
  assign selected_class = take ? candidate_class : best_class;
endmodule
