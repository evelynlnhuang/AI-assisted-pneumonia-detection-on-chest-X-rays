from pathlib import Path
import json
import tempfile
import zipfile

import numpy as np
import streamlit as st
from PIL import Image, ImageOps


MODEL_PATH = Path(__file__).with_name("xray_model.keras")
CLASS_NAMES = ("Normal", "Pneumonia")


st.set_page_config(page_title="胸部 X 光 AI 輔助判讀", page_icon="🩻", layout="centered")


@st.cache_resource(show_spinner="正在載入 AI 模型…")
def load_model(model_path: str):
    # Import lazily so the page can show a useful setup message if TensorFlow
    # has not been installed yet.
    from tensorflow import keras

    # The attached archive was saved with Keras 3.15. Its initializer configs
    # include input_axes/output_axes, which Keras 3.14 does not accept. Keep
    # the original weights untouched and make a temporary compatible archive
    # only for older Keras runtimes.
    version = tuple(int(part) for part in keras.__version__.split(".")[:2])
    if version >= (3, 15):
        return keras.models.load_model(model_path, compile=False)

    def remove_new_initializer_axes(value):
        if isinstance(value, dict):
            if value.get("class_name") in {
                "VarianceScaling",
                "GlorotUniform",
                "GlorotNormal",
                "HeUniform",
                "HeNormal",
                "LecunUniform",
                "LecunNormal",
            }:
                config = value.get("config")
                if isinstance(config, dict):
                    config.pop("input_axes", None)
                    config.pop("output_axes", None)
            for nested in value.values():
                remove_new_initializer_axes(nested)
        elif isinstance(value, list):
            for nested in value:
                remove_new_initializer_axes(nested)

    with zipfile.ZipFile(model_path, "r") as source:
        model_config = json.loads(source.read("config.json"))
        remove_new_initializer_axes(model_config)
        with tempfile.NamedTemporaryFile(
            suffix=".keras", dir=str(Path(model_path).parent), delete=False
        ) as temp_file:
            compatible_path = Path(temp_file.name)
        try:
            with zipfile.ZipFile(compatible_path, "w") as compatible_archive:
                for item in source.infolist():
                    contents = source.read(item.filename)
                    if item.filename == "config.json":
                        contents = json.dumps(model_config).encode("utf-8")
                    compatible_archive.writestr(item, contents)
        except Exception:
            compatible_path.unlink(missing_ok=True)
            raise

    try:
        return keras.models.load_model(compatible_path, compile=False)
    finally:
        compatible_path.unlink(missing_ok=True)


def prepare_image(image: Image.Image, model) -> np.ndarray:
    """Resize and format an image according to the model's input shape."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    if len(shape) != 4:
        raise ValueError(f"目前僅支援單張圖片輸入，模型輸入形狀為 {shape}。")

    # Keras image models normally use channels_last; handle channels_first too.
    channels_first = shape[1] in (1, 3, 4)
    height, width = (shape[2], shape[3]) if channels_first else (shape[1], shape[2])
    channels = shape[1] if channels_first else shape[3]
    height, width = int(height or 224), int(width or 224)
    channels = int(channels or 3)
    if channels not in (1, 3, 4):
        raise ValueError(f"不支援模型的影像通道數：{channels}。")

    image = ImageOps.exif_transpose(image)
    image = image.convert("L" if channels == 1 else "RGB")
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    if channels == 1:
        array = array[..., np.newaxis]
    elif channels == 4:
        array = np.concatenate([array, np.full((*array.shape[:2], 1), 255, dtype=np.float32)], axis=-1)

    # The supplied model is a MobileNetV2 classifier. Its standard input range
    # is [-1, 1]; other models use the common [0, 1] range.
    layer_names = [str(getattr(layer, "name", "")).lower() for layer in getattr(model, "layers", [])]
    if any("mobilenetv2" in name for name in layer_names):
        array = array / 127.5 - 1.0
    else:
        array = array / 255.0
    if channels_first:
        array = np.transpose(array, (2, 0, 1))
    return np.expand_dims(array, axis=0)


def get_probabilities(prediction: np.ndarray) -> tuple[list[str], np.ndarray]:
    values = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if values.size == 1:
        # A one-unit sigmoid output is interpreted as Pneumonia probability.
        p = float(np.clip(values[0], 0.0, 1.0))
        return list(CLASS_NAMES), np.array([1.0 - p, p])
    if values.size == 2:
        # Two output units are assumed to be ordered Normal, Pneumonia.
        if np.all(values >= 0) and np.all(values <= 1) and np.isclose(values.sum(), 1.0, atol=0.05):
            probs = values / values.sum()
        else:
            shifted = values - np.max(values)
            exp_values = np.exp(shifted)
            probs = exp_values / exp_values.sum()
        return list(CLASS_NAMES), probs
    raise ValueError(f"模型輸出 {values.size} 個數值；此頁面目前支援二分類模型。")


st.title("🩻 胸部 X 光 AI 輔助判讀")
st.caption("上傳一張胸部 X 光影像，查看模型分類結果與信心度。")

if not MODEL_PATH.is_file():
    st.error(f"找不到模型檔案：`{MODEL_PATH.name}`。請將模型放在此網頁程式同一資料夾。")
    st.stop()

uploaded_file = st.file_uploader("選擇或拖曳胸部 X 光影像", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        st.error(f"無法讀取這張圖片：{exc}")
        st.stop()

    # Keep image() arguments minimal for compatibility with older Streamlit.
    st.image(image, caption="上傳影像")

    try:
        model = load_model(str(MODEL_PATH))
        batch = prepare_image(image, model)
        with st.spinner("正在分析影像…"):
            prediction = model.predict(batch, verbose=0)
        labels, probabilities = get_probabilities(prediction)
        best_index = int(np.argmax(probabilities))

        st.subheader("AI 分類結果")
        st.metric("預測類別", labels[best_index], f"信心度 {probabilities[best_index] * 100:.1f}%")
        for label, probability in zip(labels, probabilities):
            st.write(f"**{label}**　{probability * 100:.1f}%")
            st.progress(float(probability))
    except Exception as exc:
        st.error(f"模型載入或推論失敗：{exc}")

st.caption("此結果僅供研究與輔助參考，不能取代醫師的專業診斷。")
