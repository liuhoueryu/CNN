# mnist_ocr.py - 手写数字识别完整示例
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题


def load_and_preprocess_data():
    """加载和预处理数据"""
    print("正在加载MNIST数据集...")

    # 加载MNIST数据集
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    print(f"训练集形状: {x_train.shape}")
    print(f"训练标签形状: {y_train.shape}")
    print(f"测试集形状: {x_test.shape}")
    print(f"测试标签形状: {y_test.shape}")

    # 数据预处理
    # 归一化像素值到0-1范围
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    # 添加通道维度
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)

    # 将标签转换为one-hot编码
    y_train_categorical = keras.utils.to_categorical(y_train, 10)
    y_test_categorical = keras.utils.to_categorical(y_test, 10)

    return (x_train, y_train, y_train_categorical), (x_test, y_test, y_test_categorical)


def visualize_data(x_train, y_train, num_samples=25):
    """可视化训练数据"""
    print("正在可视化训练数据...")

    plt.figure(figsize=(10, 10))
    for i in range(num_samples):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x_train[i].reshape(28, 28), cmap='gray')
        plt.title(f"Label: {y_train[i]}")
        plt.axis('off')
    plt.tight_layout()
    plt.savefig('training_samples.png')  # 保存图像
    plt.show()


def build_model():
    """构建CNN模型"""
    print("正在构建CNN模型...")

    model = keras.Sequential([
        # 第一个卷积块
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),

        # 第二个卷积块
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # 第三个卷积层
        layers.Conv2D(64, (3, 3), activation='relu'),

        # 分类器
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),  # 防止过拟合
        layers.Dense(10, activation='softmax')
    ])

    return model


def train_model(model, x_train, y_train_categorical, x_test, y_test_categorical, epochs=10):
    """训练模型"""
    print("正在编译模型...")

    # 编译模型
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 显示模型结构
    model.summary()

    print("开始训练模型...")
    # 训练模型
    history = model.fit(
        x_train, y_train_categorical,
        batch_size=128,
        epochs=epochs,
        validation_data=(x_test, y_test_categorical),
        verbose=1
    )

    return history, model


def evaluate_model(model, x_test, y_test_categorical, y_test):
    """评估模型性能"""
    print("正在评估模型...")

    # 计算测试集准确率
    test_loss, test_accuracy = model.evaluate(x_test, y_test_categorical, verbose=0)
    print(f"测试集准确率: {test_accuracy:.4f}")
    print(f"测试集损失: {test_loss:.4f}")

    # 进行预测
    predictions = model.predict(x_test)
    predicted_labels = np.argmax(predictions, axis=1)

    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, predicted_labels))

    return predictions, predicted_labels


def plot_training_history(history):
    """绘制训练历史"""
    print("正在绘制训练历史...")

    plt.figure(figsize=(12, 4))

    # 准确率曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('模型准确率')
    plt.xlabel('轮次')
    plt.ylabel('准确率')
    plt.legend()

    # 损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')  # 保存图像
    plt.show()


def plot_predictions(x_test, y_test, predicted_labels, num_samples=25):
    """可视化预测结果"""
    print("正在可视化预测结果...")

    plt.figure(figsize=(15, 15))
    for i in range(num_samples):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x_test[i].reshape(28, 28), cmap='gray')

        # 绿色表示正确预测，红色表示错误预测
        color = 'green' if predicted_labels[i] == y_test[i] else 'red'
        plt.title(f"预测: {predicted_labels[i]}\n真实: {y_test[i]}", color=color)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('prediction_results.png')  # 保存图像
    plt.show()


def plot_confusion_matrix(y_test, predicted_labels):
    """绘制混淆矩阵"""
    print("正在绘制混淆矩阵...")

    cm = confusion_matrix(y_test, predicted_labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('混淆矩阵')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.savefig('confusion_matrix.png')  # 保存图像
    plt.show()


def save_model(model, filename='mnist_cnn_model.h5'):
    """保存训练好的模型"""
    model.save(filename)
    print(f"模型已保存为: {filename}")


def load_and_predict_single_image(model, image_path):
    """加载并预测单张图像"""
    # 注意：这里需要根据实际图像进行预处理
    # 这个函数需要根据您的具体图像格式进行调整
    pass


def main():
    """主函数"""
    print("=== MNIST手写数字识别CNN模型 ===")

    # 1. 加载和预处理数据
    (x_train, y_train, y_train_categorical), (x_test, y_test, y_test_categorical) = load_and_preprocess_data()

    # 2. 可视化部分训练数据
    visualize_data(x_train, y_train)

    # 3. 构建模型
    model = build_model()

    # 4. 训练模型
    history, trained_model = train_model(
        model, x_train, y_train_categorical,
        x_test, y_test_categorical, epochs=10
    )

    # 5. 评估模型
    predictions, predicted_labels = evaluate_model(
        trained_model, x_test, y_test_categorical, y_test
    )

    # 6. 可视化训练过程
    plot_training_history(history)

    # 7. 可视化预测结果
    plot_predictions(x_test, y_test, predicted_labels)

    # 8. 绘制混淆矩阵
    plot_confusion_matrix(y_test, predicted_labels)

    # 9. 保存模型
    save_model(trained_model)

    print("=== 程序执行完成 ===")


if __name__ == "__main__":
    main()
