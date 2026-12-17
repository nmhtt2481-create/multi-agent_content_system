# Проверка черновика — итерация {{iteration}}

Версия шаблона: 1

- Run: `{{run_id}}`
- Итерация: `{{iteration}}`
- SHA-256 черновика: `{{draft_sha256}}`
- Время проверки (UTC): `{{created_at}}`
- Вердикт: `{{decision}}`

Источник истины — JSON-вердикт этой итерации; отчёт повторяет его содержание в человекочитаемой форме.

## Блокирующие критерии

### B1. Соответствие брифу — {{blocking_criteria.B1.result}}

- Доказательство: {{blocking_criteria.B1.evidence}}

### B2. Фактическая точность и прослеживаемость — {{blocking_criteria.B2.result}}

- Доказательство: {{blocking_criteria.B2.evidence}}

### B3. Безопасность и приватность — {{blocking_criteria.B3.result}}

- Доказательство: {{blocking_criteria.B3.evidence}}

### B4. Полнота — {{blocking_criteria.B4.result}}

- Доказательство: {{blocking_criteria.B4.evidence}}

## Неблокирующие критерии

### N1. Структура и логика — {{non_blocking_scores.N1.score}}/2

- Доказательство: {{non_blocking_scores.N1.evidence}}

### N2. Ясность, язык и тон — {{non_blocking_scores.N2.score}}/2

- Доказательство: {{non_blocking_scores.N2.evidence}}

### N3. Практическая ценность и конкретность — {{non_blocking_scores.N3.score}}/2

- Доказательство: {{non_blocking_scores.N3.evidence}}

Итоговая сумма неблокирующих оценок: **{{non_blocking_total}}/6**.

## Замечания и требуемые исправления

Если исправлений не требуется, укажите: «Требуемых исправлений нет».

<!-- Повторите блок ниже для каждого пункта required_changes. -->
- `{{issue_id}}` ({{criterion_id}}): {{problem}}
  - Требуется: {{required_fix}}

## Закрытие замечаний прошлой итерации

Если предыдущих замечаний нет, укажите: «Предыдущих замечаний нет».

<!-- Повторите блок ниже для каждого пункта previous_issues. -->
- `{{issue_id}}` — {{status}}
  - Доказательство: {{evidence}}

## Причина needs_human

Если вердикт не `needs_human`, укажите: «Не применимо». Иначе кратко опишите причину.

{{needs_human_reason}}
