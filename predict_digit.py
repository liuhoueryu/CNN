# predict_digit.py - 使用训练好的模型进行预测
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题
def load_trained_model(model_path='mnist_gpu_model.h5'):
    """加载训练好的模型"""
    model = tf.keras.models.load_model(model_path)
    print("模型加载成功!")
    return model


def predict_single_image(model, image_array):
    """预测单张图像"""
    # 确保图像格式正确
    if image_array.shape != (28, 28, 1):
        image_array = image_array.reshape(28, 28, 1)

    # 添加批次维度
    image_batch = np.expand_dims(image_array, axis=0)

    # 进行预测
    prediction = model.predict(image_batch)
    predicted_digit = np.argmax(prediction[0])
    confidence = np.max(prediction[0])

    return predicted_digit, confidence, prediction[0]


# 示例使用
if __name__ == "__main__":
    # 加载模型
    model = load_trained_model()

    # 加载测试数据中的一个样本进行预测
    from tensorflow.keras.datasets import mnist

    (_, _), (x_test, y_test) = mnist.load_data()

    # 选择第一个测试样本
    test_image = x_test[0]
    true_label = y_test[0]

    # 预处理图像
    test_image = test_image.astype('float32') / 255.0
    test_image = test_image.reshape(28, 28, 1)

    # 进行预测
    predicted_digit, confidence, all_probabilities = predict_single_image(model, test_image)

    # 显示结果
    print(f"真实数字: {true_label}")
    print(f"预测数字: {predicted_digit}")
    print(f"置信度: {confidence:.4f}")
    print(f"所有数字的概率: {all_probabilities}")

    # 可视化
    plt.imshow(test_image.reshape(28, 28), cmap='gray')
    plt.title(f"真实: {true_label}, 预测: {predicted_digit}, 置信度: {confidence:.4f}")
    plt.axis('off')
    plt.show()