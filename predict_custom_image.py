# predict_custom_image.py - 自定义手写数字图像预测
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import cv2
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题
def load_trained_model(model_path='mnist_gpu_model.h5'):
    """加载训练好的模型"""
    if not os.path.exists(model_path):
        print(f"错误: 模型文件 '{model_path}' 不存在!")
        print("请先运行训练代码生成模型文件")
        return None

    try:
        model = tf.keras.models.load_model(model_path)
        print("模型加载成功!")
        return model
    except Exception as e:
        print(f"加载模型时出错: {e}")
        return None


def preprocess_custom_image(image_path, show_steps=False):
    """
    预处理自定义图像，使其符合MNIST格式

    参数:
    - image_path: 图像文件路径
    - show_steps: 是否显示预处理步骤
    """
    try:
        # 1. 打开图像
        original_img = Image.open(image_path)
        if show_steps:
            plt.figure(figsize=(12, 3))
            plt.subplot(1, 5, 1)
            plt.imshow(original_img, cmap='gray')
            plt.title('原始图像')
            plt.axis('off')

        # 2. 转换为灰度图
        if original_img.mode != 'L':
            gray_img = original_img.convert('L')
        else:
            gray_img = original_img

        if show_steps:
            plt.subplot(1, 5, 2)
            plt.imshow(gray_img, cmap='gray')
            plt.title('灰度图')
            plt.axis('off')

        # 3. 调整大小为28x28像素
        resized_img = gray_img.resize((28, 28), Image.LANCZOS)

        if show_steps:
            plt.subplot(1, 5, 3)
            plt.imshow(resized_img, cmap='gray')
            plt.title('调整大小')
            plt.axis('off')

        # 4. 转换为numpy数组
        img_array = np.array(resized_img)

        # 5. 反转颜色（如果需要）- MNIST是白字黑底
        # 检测图像是白底黑字还是黑底白字
        # 如果大部分像素是亮的（白底），则需要反转
        if np.mean(img_array) > 127:
            img_array = 255 - img_array

        if show_steps:
            plt.subplot(1, 5, 4)
            plt.imshow(img_array, cmap='gray')
            plt.title('颜色反转')
            plt.axis('off')

        # 6. 归一化到0-1范围
        img_array = img_array.astype('float32') / 255.0

        # 7. 添加通道维度
        img_array = img_array.reshape(28, 28, 1)

        if show_steps:
            plt.subplot(1, 5, 5)
            plt.imshow(img_array.reshape(28, 28), cmap='gray')
            plt.title('最终处理')
            plt.axis('off')
            plt.tight_layout()
            plt.show()

        print("图像预处理完成!")
        return img_array, original_img

    except Exception as e:
        print(f"图像预处理错误: {e}")
        return None, None


def preprocess_handwritten_image(image_path, show_steps=False):
    """
    专门处理手写数字图像的预处理函数
    使用OpenCV进行更精确的处理
    """
    try:
        # 使用OpenCV读取图像
        img = cv2.imread(image_path)
        if img is None:
            print("无法读取图像文件")
            return None, None

        if show_steps:
            plt.figure(figsize=(12, 3))
            plt.subplot(1, 5, 1)
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            plt.title('原始图像')
            plt.axis('off')

        # 转换为灰度图
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if show_steps:
            plt.subplot(1, 5, 2)
            plt.imshow(gray, cmap='gray')
            plt.title('灰度图')
            plt.axis('off')

        # 应用高斯模糊去噪
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 自适应阈值处理，更好地处理光照不均
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)

        if show_steps:
            plt.subplot(1, 5, 3)
            plt.imshow(thresh, cmap='gray')
            plt.title('二值化')
            plt.axis('off')

        # 调整大小为28x28
        resized = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)

        if show_steps:
            plt.subplot(1, 5, 4)
            plt.imshow(resized, cmap='gray')
            plt.title('调整大小')
            plt.axis('off')

        # 归一化
        normalized = resized.astype('float32') / 255.0

        # 添加通道维度
        final_image = normalized.reshape(28, 28, 1)

        if show_steps:
            plt.subplot(1, 5, 5)
            plt.imshow(final_image.reshape(28, 28), cmap='gray')
            plt.title('最终图像')
            plt.axis('off')
            plt.tight_layout()
            plt.show()

        print("手写图像预处理完成!")
        return final_image, img

    except Exception as e:
        print(f"手写图像预处理错误: {e}")
        return None, None


def predict_single_image(model, processed_image):
    """使用模型预测单张图像"""
    try:
        # 添加批次维度
        image_batch = np.expand_dims(processed_image, axis=0)

        # 进行预测
        prediction = model.predict(image_batch, verbose=0)
        predicted_digit = np.argmax(prediction[0])
        confidence = np.max(prediction[0])

        # 获取所有数字的概率
        all_probabilities = prediction[0]

        return predicted_digit, confidence, all_probabilities

    except Exception as e:
        print(f"预测错误: {e}")
        return None, None, None


def display_prediction_result(original_image, processed_image, predicted_digit, confidence, all_probabilities):
    """显示预测结果"""
    plt.figure(figsize=(15, 5))

    # 显示原始图像
    plt.subplot(1, 3, 1)
    if len(original_image.shape) == 3:  # 彩色图像
        if original_image.shape[2] == 3:  # RGB
            plt.imshow(original_image)
        else:  # BGR (OpenCV格式)
            plt.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    else:  # 灰度图像
        plt.imshow(original_image, cmap='gray')
    plt.title('原始图像')
    plt.axis('off')

    # 显示处理后的图像
    plt.subplot(1, 3, 2)
    plt.imshow(processed_image.reshape(28, 28), cmap='gray')
    plt.title('处理后的图像 (28×28)')
    plt.axis('off')

    # 显示概率分布
    plt.subplot(1, 3, 3)
    digits = range(10)
    colors = ['red' if i == predicted_digit else 'blue' for i in digits]
    bars = plt.bar(digits, all_probabilities, color=colors, alpha=0.7)
    plt.xlabel('数字')
    plt.ylabel('概率')
    plt.title('预测概率分布')
    plt.xticks(digits)
    plt.grid(True, alpha=0.3)

    # 在柱状图上添加数值标签
    for bar, prob in zip(bars, all_probabilities):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height,
                 f'{prob:.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.show()

    # 打印预测结果
    print("\n" + "=" * 50)
    print("预测结果:")
    print(f"  预测数字: {predicted_digit}")
    print(f"  置信度: {confidence:.4f} ({confidence * 100:.2f}%)")
    print("=" * 50)

    # 打印所有数字的概率
    print("\n所有数字的概率:")
    for digit, prob in enumerate(all_probabilities):
        print(f"  数字 {digit}: {prob:.4f} ({prob * 100:.2f}%)")


def create_test_image(digit, save_path='test_digit.png'):
    """
    创建测试图像（用于演示）
    在实际使用中，您应该用自己的手写数字图像替换
    """
    # 创建一个简单的数字图像
    from PIL import Image, ImageDraw, ImageFont

    # 创建28x28的黑色背景图像
    img = Image.new('L', (28, 28), color=0)
    draw = ImageDraw.Draw(img)

    try:
        # 尝试使用字体（如果系统有的话）
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        # 回退到默认字体
        font = ImageFont.load_default()

    # 在图像中心绘制数字
    bbox = draw.textbbox((0, 0), str(digit), font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    x = (28 - text_width) / 2 - bbox[0]
    y = (28 - text_height) / 2 - bbox[1]

    draw.text((x, y), str(digit), fill=255, font=font)  # 白色数字

    # 保存图像
    img.save(save_path)
    print(f"测试图像已创建: {save_path} (数字 {digit})")
    return save_path


def main():
    """主函数"""
    print("=== 自定义手写数字图像预测 ===")

    # 1. 加载训练好的模型
    model = load_trained_model()
    if model is None:
        return

    # 2. 图像文件路径
    # 替换为您自己的图像文件路径
    image_path = input("请输入图像文件路径 (或按回车使用测试图像): ").strip()

    if not image_path:
        # 如果没有提供路径，创建一个测试图像
        test_digit = 7  # 可以修改这个数字来测试不同的情况
        image_path = create_test_image(test_digit)

    if not os.path.exists(image_path):
        print(f"错误: 图像文件 '{image_path}' 不存在!")
        return

    # 3. 选择预处理方法
    print("\n选择预处理方法:")
    print("1. 简单预处理 (适用于干净的背景)")
    print("2. 高级预处理 (适用于复杂背景的手写数字)")
    choice = input("请输入选择 (1 或 2): ").strip()

    show_steps = input("显示预处理步骤? (y/n): ").strip().lower() == 'y'

    # 4. 预处理图像
    if choice == '2':
        print("使用高级预处理...")
        processed_image, original_image = preprocess_handwritten_image(image_path, show_steps)
    else:
        print("使用简单预处理...")
        processed_image, original_image = preprocess_custom_image(image_path, show_steps)

    if processed_image is None:
        print("图像预处理失败!")
        return

    # 5. 进行预测
    predicted_digit, confidence, all_probabilities = predict_single_image(model, processed_image)

    if predicted_digit is None:
        print("预测失败!")
        return

    # 6. 显示结果
    display_prediction_result(original_image, processed_image, predicted_digit, confidence, all_probabilities)

    print("\n预测完成!")


if __name__ == "__main__":
    main()