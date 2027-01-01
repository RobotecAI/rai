# Copyright (C) 2024 Robotec.AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from pathlib import Path

import pytest
from langchain_core.messages import BaseMessage as LangchainBaseMessage
from langchain_core.messages import HumanMessage, convert_to_openai_messages
from PIL import Image, ImageChops
from pydub import AudioSegment
from rai.communication import HRIMessage
from rai.communication.hri_connector import HRIException
from rai.messages import MultimodalMessage as RAIMultimodalMessage


@pytest.fixture
def image():
    img = Image.new("RGB", (100, 100), color="red")
    return img


@pytest.fixture
def audio():
    audio = AudioSegment.silent(duration=1000)
    return audio


def test_initialization(image, audio):
    message = HRIMessage(
        text="Hello",
        images=[image],
        audios=[audio],
        message_author="human",
        communication_id=HRIMessage.generate_communication_id(),
        seq_no=0,
        seq_end=True,
    )

    assert message.text == "Hello"
    assert message.images == [image]
    assert message.audios == [audio]
    assert message.message_author == "human"


def test_repr():
    comm_id = HRIMessage.generate_communication_id()
    message = HRIMessage(
        text="Hello",
        message_author="ai",
        communication_id=comm_id,
        seq_no=0,
        seq_end=True,
    )

    assert (
        repr(message)
        == f"HRIMessage(type=ai, text=Hello, images=[], audios=[], communication_id={comm_id}, seq_no=0, seq_end=True)"
    )


def test_to_langchain_human():
    message = HRIMessage(
        text="Hi there",
        message_author="human",
        communication_id=HRIMessage.generate_communication_id(),
        seq_no=0,
        seq_end=True,
    )
    langchain_message = message.to_langchain()

    assert isinstance(langchain_message, HumanMessage)
    assert langchain_message.content == "Hi there"


def test_human_multimodal_round_trip(image):
    wav = Path(__file__).resolve().parents[1] / "resources" / "sine_wave.wav"
    audio = AudioSegment.from_wav(wav)
    message = HRIMessage(
        text="Describe this", images=[image], audios=[audio], message_author="human"
    )

    converted = message.to_langchain()
    assert [part["type"] for part in converted.content] == [
        "text",
        "image_url",
        "audio",
    ]
    restored = HRIMessage.from_langchain(converted)
    assert restored.text == message.text
    assert ImageChops.difference(restored.images[0], image).getbbox() is None
    assert restored.audios == [audio]


def test_audio_only_preserves_clip_order(audio):
    clips = [audio[:100], audio[:250]]
    message = HRIMessage(audios=clips, message_author="human")

    converted = message.to_langchain()
    assert HRIMessage.from_langchain(converted).audios == clips

    payload = convert_to_openai_messages(converted)
    blocks = [part for part in payload["content"] if part["type"] == "input_audio"]
    assert [part["input_audio"] for part in blocks] == [
        {"data": HRIMessage._audio_to_base64(clip), "format": "wav"} for clip in clips
    ]


def test_to_langchain_ai_multimodal(image, audio):
    message = HRIMessage(
        text="Response",
        images=[image],
        audios=[audio],
        message_author="ai",
        communication_id=HRIMessage.generate_communication_id(),
        seq_no=0,
        seq_end=True,
    )

    with pytest.raises(ValueError, match="Only human messages support audio input"):
        message.to_langchain()


def test_to_langchain_ai_images_only(image):
    message = HRIMessage(
        text="Response",
        images=[image],
        audios=[],
        message_author="ai",
        communication_id=HRIMessage.generate_communication_id(),
        seq_no=0,
        seq_end=True,
    )

    langchain_message = message.to_langchain()

    assert isinstance(langchain_message, RAIMultimodalMessage)
    assert len(langchain_message.images) == 1
    assert langchain_message.audios == []


def test_from_langchain_human():
    langchain_message = HumanMessage(content="Hello")
    hri_message = HRIMessage.from_langchain(
        langchain_message,
        communication_id=HRIMessage.generate_communication_id(),
    )

    assert hri_message.text == "Hello"
    assert hri_message.images == []
    assert hri_message.audios == []
    assert hri_message.message_author == "human"


def test_from_langchain_invalid_type():
    langchain_message = LangchainBaseMessage(content="Hi", type="bot")
    with pytest.raises(ValueError):
        HRIMessage.from_langchain(langchain_message)


def test_to_langchain_unspecified_author():
    message = HRIMessage(text="Test", message_author="unspecified")
    with pytest.raises(ValueError):
        message.to_langchain()


def test_from_langchain_missing_type():
    rai_message = RAIMultimodalMessage(content="No type", type="")
    with pytest.raises(ValueError):
        HRIMessage.from_langchain(rai_message)


def test_hri_exception_init():
    msg = "Something happened"
    with pytest.raises(HRIException) as e:
        raise HRIException(msg)

    assert str(e.value) == msg


def test_hri_message_bool(audio, image):
    from itertools import product

    # True, False
    for text, images, audios in product([True, False], [True, False], [True, False]):
        message = HRIMessage(
            text="text" if text else "",
            images=[image] if images else [],
            audios=[audio] if audios else [],
        )
        if any([text, images, audios]):
            assert bool(message)
        else:
            assert not bool(message)


def test_base64_to_and_from_image(image):
    def images_equal(img1, img2):
        return ImageChops.difference(img1, img2).getbbox() is None

    base64_image = HRIMessage._image_to_base64(image)
    assert isinstance(base64_image, str)
    assert images_equal(HRIMessage._base64_to_image(base64_image), image)


def test_base64_to_and_from_audio(audio):
    base64_audio = HRIMessage._audio_to_base64(audio)
    assert isinstance(base64_audio, str)
    assert HRIMessage._base64_to_audio(base64_audio) == audio
