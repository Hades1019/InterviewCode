# wechat-search-round1@leetcode 螺旋矩阵
def solve(matrix):
    m = len(matrix)
    n = len(matrix[0])

    # print(m, n)
    dir = [[0, 1], [1, 0], [0, -1], [-1, 0]]
    vis = [[0 for i in range(n)] for j in range(m)]
    res = []

    x, y = 0, 0
    d_idx = 0
    res.append(matrix[0][0])
    vis[0][0] = 1

    while len(res) < m * n:
        nx, ny = x + dir[d_idx][0], y + dir[d_idx][1]
        if 0 <= nx < m and 0 <= ny < n and vis[nx][ny] == 0:
            vis[nx][ny] = 1
            res.append(matrix[nx][ny])
        else:
            d_idx = (d_idx + 1) % 4
            nx, ny = x + dir[d_idx][0], y + dir[d_idx][1]
            res.append(matrix[nx][ny])
        # print(nx, ny)
        x, y = nx, ny

    return res


def test():
    input1 = [[1,2,3],[4,5,6],[7,8,9]]
    target1 = [1,2,3,6,9,8,7,4,5]

    input2 = [[1,2,3,4],[5,6,7,8],[9,10,11,12]]
    target2 = [1,2,3,4,8,12,11,10,9,5,6,7]


    res = solve(input1)
    assert res == target1
    print("True")

    res = solve(input2)
    assert res == target2
    print("True")

test()