# mnist_gpu_training.py - 使用GPU训练MNIST模型
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import time
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题
def setup_gpu():
    """设置GPU配置"""
    # 获取所有可用的GPU
    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        try:
            # 设置内存增长，避免一次性占用所有GPU内存
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            # 设置可见的GPU（可选）
            # tf.config.set_visible_devices(gpus[0], 'GPU')

            print(f"使用 {len(gpus)} 个GPU进行训练")
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"{len(gpus)} 物理GPU, {len(logical_gpus)} 逻辑GPU")

        except RuntimeError as e:
            print(f"GPU设置错误: {e}")
    else:
        print("警告: 未找到GPU，将使用CPU训练")


def create_model():
    """创建CNN模型"""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    return model


def train_with_gpu_strategy():
    """使用GPU策略进行训练"""
    # 检查是否有多个GPU
    gpus = tf.config.list_physical_devices('GPU')

    if len(gpus) > 1:
        print(f"检测到 {len(gpus)} 个GPU，使用MirroredStrategy进行分布式训练")
        # 多GPU策略
        strategy = tf.distribute.MirroredStrategy()

        with strategy.scope():
            model = create_model()
            model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
    else:
        # 单GPU或CPU
        print("使用单GPU/CPU训练")
        model = create_model()
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

    return model


def load_data():
    """加载和预处理数据"""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # 预处理
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    return (x_train, y_train), (x_test, y_test)


def benchmark_training():
    """基准测试：比较GPU和CPU性能"""
    print("开始基准测试...")

    # 加载数据
    (x_train, y_train), (x_test, y_test) = load_data()

    # 测试不同批量大小
    batch_sizes = [32, 64, 128, 256, 512]
    results = []

    for batch_size in batch_sizes:
        print(f"\n测试批量大小: {batch_size}")

        # 创建新模型
        model = create_model()
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # 训练一个epoch并计时
        start_time = time.time()

        history = model.fit(
            x_train, y_train,
            batch_size=batch_size,
            epochs=1,
            validation_data=(x_test, y_test),
            verbose=0
        )

        end_time = time.time()
        epoch_time = end_time - start_time

        results.append({
            'batch_size': batch_size,
            'time_per_epoch': epoch_time,
            'accuracy': history.history['accuracy'][0]
        })

        print(f"  每个epoch时间: {epoch_time:.2f}秒")
        print(f"  准确率: {history.history['accuracy'][0]:.4f}")

    return results


def main():
    """主函数"""
    print("=== MNIST GPU训练示例 ===")

    # 设置GPU
    setup_gpu()

    # 加载数据
    print("加载数据...")
    (x_train, y_train), (x_test, y_test) = load_data()

    # 创建并编译模型
    print("创建模型...")
    model = train_with_gpu_strategy()

    # 显示模型结构
    model.summary()

    # 训练模型
    print("开始训练...")
    start_time = time.time()

    history = model.fit(
        x_train, y_train,
        batch_size=128,  # GPU可以处理更大的批量大小
        epochs=10,
        validation_data=(x_test, y_test),
        verbose=1
    )

    end_time = time.time()
    total_time = end_time - start_time
    print(f"\n训练完成! 总时间: {total_time:.2f}秒")

    # 评估模型
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"测试集准确率: {test_accuracy:.4f}")

    # 保存模型
    model.save('mnist_gpu_model.h5')
    print("模型已保存为 'mnist_gpu_model.h5'")

    # 绘制训练历史
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率')
    plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.title('模型准确率 (GPU训练)')
    plt.xlabel('轮次')
    plt.ylabel('准确率')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失 (GPU训练)')
    plt.xlabel('轮次')
    plt.ylabel('损失')
    plt.legend()

    plt.tight_layout()
    plt.savefig('gpu_training_history.png')
    plt.show()

    # 运行基准测试
    print("\n运行基准测试...")
    benchmark_results = benchmark_training()

    # 显示基准测试结果
    print("\n基准测试结果:")
    for result in benchmark_results:
        print(f"批量大小 {result['batch_size']}: {result['time_per_epoch']:.2f}秒/epoch")


if __name__ == "__main__":
    main()