# mixed_precision_complete.py - 完整的混合精度训练示例
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import time
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题


def check_gpu_compatibility():
    """检查GPU是否支持混合精度"""
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print("❌ 未找到GPU，混合精度需要GPU支持")
        return False

    print(f"✅ 找到 {len(gpus)} 个GPU设备")

    # 检查计算能力（需要7.0+支持Tensor Core）
    for gpu in gpus:
        try:
            details = tf.config.experimental.get_device_details(gpu)
            compute_capability = details.get('compute_capability', (0, 0))
            print(f"GPU计算能力: {compute_capability}")

            if compute_capability[0] >= 7:
                print("✅ GPU支持混合精度训练")
                return True
            else:
                print("⚠️ GPU可能不完全支持混合精度加速")
                return True
        except:
            print("⚠️ 无法获取GPU详细信息，但将继续尝试混合精度")
            return True

    return True


def setup_mixed_precision():
    """设置混合精度策略"""
    # 设置混合精度策略
    policy = tf.keras.mixed_precision.Policy('mixed_float16')
    tf.keras.mixed_precision.set_global_policy(policy)

    print("混合精度设置完成:")
    print(f"  计算数据类型: {policy.compute_dtype}")  # 应为float16
    print(f"  变量数据类型: {policy.variable_dtype}")  # 应为float32

    return policy


def create_mixed_precision_model(input_shape=(28, 28, 1), num_classes=10):
    """
    创建适用于混合精度的模型

    重要: 输出层必须使用float32以确保数值稳定性
    """
    # 模型构建在混合精度策略下会自动处理数据类型
    model = keras.Sequential([
        # 卷积层
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),  # BatchNorm有助于混合精度训练的稳定性
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),

        # 分类头
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        # 输出层：必须明确使用float32
        layers.Dense(num_classes, activation='softmax', dtype='float32')
    ])

    return model


def create_optimized_dataset(batch_size=512):
    """创建优化的数据管道"""
    # 加载MNIST数据
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    def preprocess(images, labels):
        """数据预处理函数"""
        # 转换为float32并归一化
        images = tf.cast(images, tf.float32) / 255.0
        # 添加通道维度
        images = tf.expand_dims(images, -1)
        # one-hot编码标签
        labels = tf.one_hot(labels, 10)
        return images, labels

    # 创建训练数据集
    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_dataset = train_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset = train_dataset.shuffle(10000)
    train_dataset = train_dataset.batch(batch_size)
    train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

    # 创建测试数据集
    test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_dataset = test_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    test_dataset = test_dataset.batch(batch_size)
    test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

    return train_dataset, test_dataset


class MixedPrecisionCallback(keras.callbacks.Callback):
    """混合精度训练回调"""

    def on_epoch_begin(self, epoch, logs=None):
        print(f"Epoch {epoch + 1}: 使用混合精度训练")

    def on_batch_begin(self, batch, logs=None):
        # 可以在这里添加批量级别的监控
        pass


def create_optimizer(learning_rate=0.001):
    """创建适用于混合精度的优化器"""
    # 使用动态学习率或标准优化器
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

    # 对于混合精度，可以包装优化器（可选，TF 2.4+会自动处理）
    # optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)

    return optimizer


def benchmark_training_comparison():
    """比较混合精度与标准训练的性能"""
    print("开始性能基准测试...")

    # 加载数据
    train_dataset, test_dataset = create_optimized_dataset(batch_size=512)

    results = []

    # 测试标准float32训练
    print("\n1. 标准float32训练测试")
    tf.keras.mixed_precision.set_global_policy('float32')

    model_float32 = create_mixed_precision_model()
    model_float32.compile(
        optimizer=create_optimizer(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    start_time = time.time()
    history_float32 = model_float32.fit(
        train_dataset,
        epochs=2,  # 只训练2个epoch用于测试
        validation_data=test_dataset,
        verbose=1
    )
    float32_time = time.time() - start_time

    # 测试混合精度训练
    print("\n2. 混合精度训练测试")
    setup_mixed_precision()

    model_mixed = create_mixed_precision_model()
    model_mixed.compile(
        optimizer=create_optimizer(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    start_time = time.time()
    history_mixed = model_mixed.fit(
        train_dataset,
        epochs=2,
        validation_data=test_dataset,
        verbose=1
    )
    mixed_time = time.time() - start_time

    # 计算加速比
    speedup = float32_time / mixed_time

    results = {
        'float32_time': float32_time,
        'mixed_time': mixed_time,
        'speedup': speedup,
        'float32_accuracy': history_float32.history['val_accuracy'][-1],
        'mixed_accuracy': history_mixed.history['val_accuracy'][-1]
    }

    return results


def train_with_mixed_precision(epochs=10, batch_size=512):
    """完整的混合精度训练流程"""
    print("=== 混合精度训练开始 ===")

    # 1. 检查GPU兼容性
    if not check_gpu_compatibility():
        print("无法进行混合精度训练")
        return None

    # 2. 设置混合精度
    policy = setup_mixed_precision()

    # 3. 创建优化的数据管道
    print("创建数据管道...")
    train_dataset, test_dataset = create_optimized_dataset(batch_size=batch_size)

    # 4. 创建模型
    print("创建混合精度模型...")
    model = create_mixed_precision_model()

    # 5. 编译模型
    print("编译模型...")
    model.compile(
        optimizer=create_optimizer(),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 显示模型结构
    model.summary()

    # 6. 准备回调函数
    callbacks = [
        MixedPrecisionCallback(),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            'best_mixed_precision_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ]

    # 7. 训练模型
    print("开始混合精度训练...")
    start_time = time.time()

    history = model.fit(
        train_dataset,
        epochs=epochs,
        validation_data=test_dataset,
        callbacks=callbacks,
        verbose=1
    )

    training_time = time.time() - start_time
    print(f"训练完成! 总时间: {training_time:.2f}秒")

    # 8. 评估模型
    print("评估模型...")
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)
    print(f"测试集准确率: {test_accuracy:.4f}")

    # 保存最终模型
    model.save('final_mixed_precision_model.h5')
    print("模型已保存")

    return model, history, training_time


def plot_comparison_results(results):
    """绘制性能比较结果"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 训练时间比较
    times = [results['float32_time'], results['mixed_time']]
    labels = ['Float32', 'Mixed Precision']
    colors = ['lightblue', 'lightcoral']

    bars = ax1.bar(labels, times, color=colors, alpha=0.7)
    ax1.set_ylabel('训练时间 (秒)')
    ax1.set_title('训练时间比较')
    ax1.grid(True, alpha=0.3)

    # 在柱状图上添加数值
    for bar, time_val in zip(bars, times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{time_val:.2f}s', ha='center', va='bottom')

    # 准确率比较
    accuracies = [results['float32_accuracy'], results['mixed_accuracy']]
    bars2 = ax2.bar(labels, accuracies, color=colors, alpha=0.7)
    ax2.set_ylabel('验证准确率')
    ax2.set_title('准确率比较')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)

    # 在柱状图上添加数值
    for bar, acc in zip(bars2, accuracies):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{acc:.4f}', ha='center', va='bottom')

    # 添加加速比信息
    speedup = results['speedup']
    fig.suptitle(f'混合精度训练加速比: {speedup:.2f}x', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('mixed_precision_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_training_history(history):
    """绘制训练历史"""
    plt.figure(figsize=(12, 4))

    # 准确率
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='训练准确率', linewidth=2)
    plt.plot(history.history['val_accuracy'], label='验证准确率', linewidth=2)
    plt.title('模型准确率 (混合精度)')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 损失
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='训练损失', linewidth=2)
    plt.plot(history.history['val_loss'], label='验证损失', linewidth=2)
    plt.title('模型损失 (混合精度)')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mixed_precision_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    """主函数"""
    print("=== TensorFlow 混合精度训练演示 ===")

    # 运行基准测试比较
    print("进行基准测试比较...")
    benchmark_results = benchmark_training_comparison()

    print(f"\n基准测试结果:")
    print(f"Float32训练时间: {benchmark_results['float32_time']:.2f}秒")
    print(f"混合精度训练时间: {benchmark_results['mixed_time']:.2f}秒")
    print(f"加速比: {benchmark_results['speedup']:.2f}x")
    print(f"Float32准确率: {benchmark_results['float32_accuracy']:.4f}")
    print(f"混合精度准确率: {benchmark_results['mixed_accuracy']:.4f}")

    # 绘制比较结果
    plot_comparison_results(benchmark_results)

    # 完整训练
    print("\n开始完整混合精度训练...")
    model, history, training_time = train_with_mixed_precision(epochs=15, batch_size=1024)

    if model is not None:
        # 绘制训练历史
        plot_training_history(history)

        print(f"\n=== 训练总结 ===")
        print(f"最终验证准确率: {history.history['val_accuracy'][-1]:.4f}")
        print(f"总训练时间: {training_time:.2f}秒")
        print(f"平均每个epoch时间: {training_time / len(history.history['accuracy']):.2f}秒")


if __name__ == "__main__":
    main()
