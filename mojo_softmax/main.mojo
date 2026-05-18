from std.math import abs, exp


def row_major_index(row: Int, col: Int, width: Int) -> Int:
    return row * width + col


def softmax_reference(
    input: List[Float32], height: Int, width: Int
) -> List[Float32]:
    var output = List[Float32]()
    output.resize(height * width, 0.0)

    for row in range(height):
        var row_start = row * width
        var max_value = input[row_start]
        for col in range(1, width):
            var value = input[row_start + col]
            if value > max_value:
                max_value = value

        var divisor: Float32 = 0.0
        for col in range(width):
            divisor += exp(input[row_start + col] - max_value)

        for col in range(width):
            var idx = row_start + col
            output[idx] = exp(input[idx] - max_value) / divisor

    return output^


def softmax_online(
    input: List[Float32], height: Int, width: Int
) -> List[Float32]:
    var output = List[Float32]()
    output.resize(height * width, 0.0)

    for row in range(height):
        var row_start = row * width
        var max_value: Float32 = 0.0
        var divisor: Float32 = 0.0

        # Port of CUDA variant 8's online normalization: max and divisor are
        # accumulated together, rescaling the divisor when a new max appears.
        for col in range(width):
            var value = input[row_start + col]
            if value > max_value:
                divisor *= exp(max_value - value)
                max_value = value
            divisor += exp(value - max_value)

        for col in range(width):
            var idx = row_start + col
            output[idx] = exp(input[idx] - max_value) / divisor

    return output^


def assert_close(actual: Float32, expected: Float32, tolerance: Float32) raises:
    var delta = abs(actual - expected)
    if delta > tolerance:
        raise Error(
            "value mismatch: actual="
            + String(actual)
            + " expected="
            + String(expected)
            + " delta="
            + String(delta)
        )


def check_case(
    name: String, input: List[Float32], height: Int, width: Int
) raises:
    var expected = softmax_reference(input, height, width)
    var actual = softmax_online(input, height, width)

    for row in range(height):
        var sum: Float32 = 0.0
        for col in range(width):
            var idx = row_major_index(row, col, width)
            assert_close(actual[idx], expected[idx], 0.00001)
            sum += actual[idx]
        assert_close(sum, 1.0, 0.00001)

    print("ok:", name, "(", height, "x", width, ")")


def make_input(height: Int, width: Int) -> List[Float32]:
    var values = List[Float32]()
    values.resize(height * width, 0.0)

    for row in range(height):
        for col in range(width):
            var idx = row_major_index(row, col, width)
            var centered_col = Float32((col % 17) - 8) * 0.25
            var row_bias = Float32(row - 2) * 0.125
            var alternating = Float32((idx % 5) - 2) * 0.05
            values[idx] = centered_col + row_bias + alternating

    return values^


def main() raises:
    var small = [
        Float32(1.0),
        Float32(2.0),
        Float32(3.0),
        Float32(4.0),
        Float32(-2.0),
        Float32(-1.0),
    ]
    check_case("small", small, 2, 3)
    check_case("single-row", make_input(1, 16), 1, 16)
    check_case("cuda-default-ish", make_input(4, 1024), 4, 1024)
    check_case("wide", make_input(3, 4096), 3, 4096)
    print("mojo_softmax tests passed")
