import os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# --- НАСТРОЙКИ ---
# Укажите точные имена тегов, если они отличаются.
# Если оставить как есть, скрипт попытается найти их автоматически.
TRAIN_TAG = "train/loss"
EVAL_TAG = "eval/loss"

# Сопоставление названий в таблице и путей к директориям с логами
DATASETS = {
    "train_1k": "logs/bc_1k/checkpoints",
    "train_10k": "logs/bc_10k/checkpoints"
}

def extract_losses(log_dir):
    """Извлекает нужные метрики из директории с логами."""
    if not os.path.exists(log_dir):
        print(f"[!] Директория не найдена: {log_dir}")
        return None, None, None

    try:
        # Загружаем все скалярные данные
        acc = EventAccumulator(log_dir, size_guidance={"scalars": 0})
        acc.Reload()
        tags = acc.Tags()["scalars"]

        # Автопоиск тегов, если стандартные не найдены
        t_tag = TRAIN_TAG if TRAIN_TAG in tags else next((t for t in tags if 'train' in t.lower() and 'loss' in t.lower()), None)
        e_tag = EVAL_TAG if EVAL_TAG in tags else next((t for t in tags if ('eval' in t.lower() or 'val' in t.lower()) and 'loss' in t.lower()), None)

        if not t_tag or not e_tag:
            print(f"[!] Не удалось найти теги для {log_dir}.")
            print(f"    Доступные теги: {tags}")
            return None, None, None

        train_events = acc.Scalars(t_tag)
        eval_events = acc.Scalars(e_tag)

        # Извлекаем значения
        final_train = train_events[-1].value if train_events else float('nan')
        final_eval = eval_events[-1].value if eval_events else float('nan')
        best_eval = min(event.value for event in eval_events) if eval_events else float('nan')

        return final_train, final_eval, best_eval

    except Exception as e:
        print(f"[!] Ошибка при чтении {log_dir}: {e}")
        return None, None, None

def main():
    results = []

    # Собираем данные
    for name, path in DATASETS.items():
        print(f"Чтение логов: {name} ({path})...")
        t_loss, e_loss, b_loss = extract_losses(path)
        results.append((name, t_loss, e_loss, b_loss))

    # Форматирование и вывод таблицы
    print("\n" + "="*85)

    # Заголовки (с выравниванием)
    header = f"| {'Датасет':<12} | {'Финальный train loss':<20} | {'Финальный eval loss':<20} | {'Лучший eval loss':<20} |"
    separator = "-" * len(header)

    print(separator)
    print(header)
    print(separator)

    # Строки с данными
    for name, t_loss, e_loss, b_loss in results:
        # Красиво форматируем числа (4 знака после запятой), если они не None
        t_str = f"{t_loss:.4f}" if isinstance(t_loss, float) else "N/A"
        e_str = f"{e_loss:.4f}" if isinstance(e_loss, float) else "N/A"
        b_str = f"{b_loss:.4f}" if isinstance(b_loss, float) else "N/A"

        row = f"| {name:<12} | {t_str:>20} | {e_str:>20} | {b_str:>20} |"
        print(row)

    print(separator + "\n")

if __name__ == "__main__":
    main()
