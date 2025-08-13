
def partition(nums, low, high):
    i = low - 1
    pivot = nums[high]

    for j in range(low, high):
        if nums[j] < pivot:
            i = i + 1
            nums[i], nums[j] = nums[j], nums[i]
    nums[i + 1], nums[high] = nums[high], nums[i + 1]
    return i + 1


def quicksort(nums, low, high):
    if low < high:
        pi = partition(nums, low, high)
        quicksort(nums, low, pi - 1)
        quicksort(nums, pi + 1, high)
    return nums

def test():
    arr = [10, 7, 8, 9, 1, 5]
    print(arr)
    quicksort(arr, 0, len(arr) - 1)
    print(arr)

test()