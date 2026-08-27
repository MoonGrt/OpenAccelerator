// Standalone demonstration descriptor used only by `make component`.
/* verilator lint_off DECLFILENAME */
package OpenAccelDescriptorPkg;
  localparam integer OA_PARAM_COUNT=2;
  localparam integer OA_PARAM_ELEMENTS=6;
  localparam integer OA_P_BASE [0:1]='{0,4};
  localparam integer OA_P_COUNT [0:1]='{4,2};
  localparam integer OA_P_WIDTH [0:1]='{1,4};
  localparam integer OA_P_SIGNED [0:1]='{1,1};
endpackage
/* verilator lint_on DECLFILENAME */
