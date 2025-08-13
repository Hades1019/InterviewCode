import unittest
from quicksort import quicksort

class MyTestCase(unittest.TestCase):
    def test_quicksort(self):
        nums = [10, 7, 8, 9, 1, 5]
        target = [1, 5, 7, 8, 9, 10]
        output = quicksort(nums.copy(), 0, len(nums) - 1)

        assert target == output


if __name__ == '__main__':
    unittest.main()
