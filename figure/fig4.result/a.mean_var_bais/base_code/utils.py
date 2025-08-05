import numpy as np
def rmse(matrix1, matrix2):
    """
    计算两个二维矩阵的均方根误差（RMSE）。

    参数：
    - matrix1, matrix2: 两个二维矩阵，形状相同。

    返回值：
    - rmse_value: RMSE 值。
    """
    # 计算平方差
    squared_diff = (matrix1 - matrix2) ** 2

    # 计算均方根误差
    mean_squared_diff = np.mean(squared_diff)
    rmse_value = np.sqrt(mean_squared_diff)

    return rmse_value

def corr(matrix1, matrix2):
    """
    计算两个二维矩阵的相关系数（Pearson Correlation Coefficient）。

    参数：
    - matrix1, matrix2: 两个二维矩阵，形状相同。

    返回值：
    - correlation: 相关系数值。
    """
    # 计算相关系数
    correlation_matrix = np.corrcoef(matrix1.flatten(), matrix2.flatten())
    correlation = correlation_matrix[0, 1]

    return correlation

def psnr(image1, image2, max_var=320):
    """
    计算两个图像的峰值信噪比（PSNR）。

    参数：
    - image1, image2: 两个图像的像素值矩阵，形状相同。
    - max_val: 图像像素的最大值（默认为255）。

    返回值：
    - psnr_value: PSNR 值。
    """
    # 将图像转换为浮点数类型
    image1 = image1.astype(np.float64)
    image2 = image2.astype(np.float64)

    # 计算均方误差（MSE）
    mse = np.mean((image1 - image2) ** 2)

    # 计算 PSNR 值
    if mse == 0:
        psnr_value = float('inf')  # 如果 MSE 为零，则 PSNR 为无穷大
    else:
        psnr_value = 20 * np.log10(max_var / np.sqrt(mse))

    return psnr_value
def mae(matrix1, matrix2):
    """
    计算两个二维矩阵的平均绝对误差（MAE）。

    参数：
    - matrix1, matrix2: 两个二维矩阵，形状相同。

    返回值：
    - mae_value: MAE 值。
    """
    # 计算绝对误差
    abs_diff = np.abs(matrix1 - matrix2)

    # 计算平均绝对误差
    mae_value = np.mean(abs_diff)

    return mae_value

class AverageMeter(object):

    def __init__(self):
        self.reset()
        self.epoch_loss = []

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0

    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt
    def eopch_update(self):
        self.epoch_loss.append(self.avg.item())
        self.reset()

class Mean_Accumulator(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.value = None
        self.count = 0
    def update(self, value, n=1):
        if self.value is None:
            self.value = value
            self.count = n
        else:
            self.value += value
            self.count += n
    def avg(self):
        return self.value/self.count
    