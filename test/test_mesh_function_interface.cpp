#include "include/test_neso_particles.hpp"

TEST(MeshFunctionInterface, sub_mesh) {

  SubMesh a0(0);
  SubMesh a1(0);
  SubMesh b0(1);

  ASSERT_EQ(a0, a1);
  ASSERT_FALSE(a0 < a1);
  ASSERT_FALSE(a1 < a0);
  ASSERT_TRUE(a0 < b0);
  ASSERT_TRUE(a1 < b0);
}

TEST(MeshFunctionInterface, function_space) {

  {
    SubMesh a0(0);
    FunctionSpace fs0(a0, 0, 0);
    FunctionSpace fs1(a0, 0, 0);
    ASSERT_FALSE(fs0 < fs1);
    ASSERT_FALSE(fs1 < fs0);
  }

  {
    SubMesh a0(0);
    FunctionSpace fs0(a0, 0, 0);
    FunctionSpace fs1(a0, 1, 1);
    ASSERT_TRUE(fs0 < fs1);
    ASSERT_FALSE(fs1 < fs0);

    std::map<FunctionSpace, int> tt;
    tt[fs0] = 1;
    ASSERT_EQ(tt.count(fs0), 1);
    ASSERT_EQ(tt.count(fs1), 0);
  }
}
