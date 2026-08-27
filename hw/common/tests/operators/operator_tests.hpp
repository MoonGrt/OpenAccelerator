#pragma once

class VOperatorTestTop;

// Run all combinational and streaming operator-family regressions.  Keeping
// this separate from main makes the suite reusable by backend-specific smoke
// runners without duplicating golden behavior.
void runOperatorTests(VOperatorTestTop &device);
