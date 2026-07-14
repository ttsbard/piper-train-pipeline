#!/usr/bin/env python3
import os
import wave
import numpy as np
import torch

def resample_24k_to_22k(audio_tensor):
    # original sample rate = 24000
    # target sample rate = 22050
    audio_np = audio_tensor.numpy() if isinstance(audio_tensor, torch.Tensor) else audio_tensor
    num_samples = len(audio_np)
    new_num_samples = int(num_samples * 22050 / 24000)
    indices = np.linspace(0, num_samples - 1, new_num_samples)
    resampled_np = np.interp(indices, np.arange(num_samples), audio_np)
    return torch.from_numpy(resampled_np)

def save_wav(path, audio_tensor, sample_rate=22050):
    # Конвертируем PyTorch-тензор в numpy
    audio_data = audio_tensor.numpy()
    
    # Нормализуем аудио в диапазон 16-бит PCM
    audio_data = (audio_data * 32767).astype(np.int16)
    
    # Записываем WAV-файл стандартными средствами Python
    with wave.open(path, 'wb') as wav_file:
        wav_file.setnchannels(1)      # Моно звук
        wav_file.setsampwidth(2)       # 2 байта = 16 бит
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(audio_data.tobytes())

def main():
    print("=== Генератор тестового датасета через Silero TTS ===")
    
    # Папка назначения (по умолчанию в корне проекта)
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
    wavs_dir = os.path.join(output_dir, "wavs")
    metadata_path = os.path.join(output_dir, "metadata.csv")
    
    print(f"Целевая директория: {output_dir}")
    os.makedirs(wavs_dir, exist_ok=True)

    # 1. Проверяем доступность CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используемое устройство: {device}")

    # 2. Скачивание и инициализация модели Silero TTS
    print("Загрузка модели Silero TTS v4...")
    try:
        model, _ = torch.hub.load(
            repo_or_dir='snakers4/silero-models',
            model='silero_tts',
            language='ru',
            speaker='v4_ru'
        )
        model.to(device)
        print("Модель успешно загружена!")
    except Exception as e:
        print(f"Ошибка загрузки модели Silero: {e}")
        return

    # 3. Базовый текстовый корпус для генерации
    base_sentences = [
        "Привет! Это тестовая запись для обучения модели синтеза речи.",
        "Мы проверяем, насколько хорошо Piper сможет скопировать голос.",
        "Легковесные модели работают локально на мобильных телефонах.",
        "Для качественного результата нужно собрать чистые аудиозаписи.",
        "Использование графического процессора значительно ускоряет обучение.",
        "Синтезированный голос звучит достаточно естественно.",
        "Системы помощи людям с дефектами речи очень важны.",
        "Офлайн работа гарантирует конфиденциальность пользовательских данных.",
        "Скрипт автоматически нарезает аудиофайлы и готовит разметку.",
        "Тестирование пайплайна проходит успешно.",
        "Каждое слово имеет значение в контексте синтеза речи.",
        "Современные технологии искусственного интеллекта развиваются быстро.",
        "Для подготовки хорошего датасета требуется терпение.",
        "Правильное произношение и интонация играют важную роль.",
        "Мы проводим тесты на локальном компьютере.",
        "Эта модель будет использоваться на устройствах под управлением Android.",
        "Итоговый файл экспортируется в формат ONNX.",
        "Задержка генерации звука должна быть минимальной.",
        "Голосовой помощник работает без подключения к сети интернет.",
        "Качественный микрофон улучшает результаты обучения."
    ]

    # Дублируем фразы, чтобы получить достаточно большой корпус для теста (~300 фраз = ~20 минут аудио)
    multiplier = 15
    sentences = base_sentences * multiplier
    print(f"Всего предложений для генерации: {len(sentences)}")

    # 4. Процесс генерации
    success_count = 0
    with open(metadata_path, "w", encoding="utf-8") as metadata:
        for i, text in enumerate(sentences):
            file_id = f"test_{i:04d}"
            wav_path = os.path.join(wavs_dir, f"{file_id}.wav")
            
            speaker = 'aidar'
            
            try:
                # Генерация аудио-тензора на 24000 Гц (поддерживается Silero v4)
                audio_24k = model.apply_tts(text=text, speaker=speaker, sample_rate=24000)
                
                # Перенос тензора на CPU для ресемплирования в numpy
                audio_24k_cpu = audio_24k.to('cpu')
                
                # Ресемплирование в 22050 Гц для Piper
                audio_22k = resample_24k_to_22k(audio_24k_cpu)
                
                # Сохранение в WAV
                save_wav(wav_path, audio_22k, sample_rate=22050)
                
                # Запись в метаданные в формате LJSpeech (file_id|text)
                metadata.write(f"{file_id}|{text}\n")
                success_count += 1
                
                if success_count % 50 == 0:
                    print(f"Сгенерировано {success_count}/{len(sentences)} файлов...")
            except Exception as e:
                print(f"Ошибка при обработке фразы {i} ({text}): {e}")

    print("\n=== Генерация завершена! ===")
    print(f"Успешно создано файлов: {success_count} из {len(sentences)}")
    print(f"Аудиофайлы сохранены в: {wavs_dir}")
    print(f"Файл метаданных сохранен в: {metadata_path}")
    print("Теперь папка 'dataset' готова к копированию на GPU-сервер.")

if __name__ == "__main__":
    main()
