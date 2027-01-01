# AOI Scheduled Tasks

## Overview

AOI Scheduled Tasks is a local, persistent scheduler for one-time and calendar-based recurring work. It is implemented inside aoi-server and uses AOI's own locally loaded language model for the scheduled generation step.

No external LLM, inference endpoint, API, push provider, cloud scheduler, or remote notification service is used.

## Supported schedules

- One-time execution at an RFC 3339 date/time.
- Daily repetition, optionally every N days.
- Weekly repetition, optionally every N weeks on one or more selected weekdays.
- Monthly repetition, optionally every N months on a selected day (1–31).
- Yearly repetition, optionally every N years on a selected month and day.

Recurring schedules store an IANA time-zone name and a local wall-clock time. This keeps a task at the selected local hour when daylight-saving offsets change. Weekdays use ISO numbering (Monday=1 through Sunday=7).

Calendar edge cases are deterministic:

- A monthly day that does not exist in a month (for example, the 31st in February) is skipped; the task is not silently moved to the last day of that month.
- A yearly February 29 schedule runs only in leap years. The selected interval is applied to the start year; schedules whose interval can never land on a leap year are rejected at creation.
- If a local time is skipped by a daylight-saving transition, the occurrence is moved to the first valid local minute after the gap, bounded to a three-hour search.
- If a local time is ambiguous during a daylight-saving transition, the earlier of the two instants is selected. The later copy is skipped even if the first copy has already passed, preventing two runs for one calendar occurrence.

The recurrence anchor is the selected start date. An interval of 2 means every two days, weeks, months, or years. Intervals are bounded to 1–366.

## Execution and reliability model

The scheduler is a single Tokio worker owned by the AOI server process. It claims one due task under the task-store mutex, persists the claim, executes it, then persists the outcome before claiming another task. This prevents overlapping duplicate claims within one process and avoids concurrent inference jobs from the scheduler.

The store is AOI_DATA_DIR/scheduled-tasks.json (default data directory: ./data). Writes use a temporary file, file synchronization, and atomic replacement. Unix synchronizes the parent directory; Windows uses the Win32 replacement operation with write-through semantics. The store has a versioned schema and bounded size. The active task limit is 100 and the total saved-task limit is 256.

A process restart recovers tasks that were marked as running and makes the interrupted occurrence due again. This is an at-least-once execution model across crashes: if the process stops after generating a result but before durably saving it, AOI may generate that same reminder again after restart. Scheduled actions are restricted to local text generation, so this retry cannot repeat an email send, purchase, file mutation, or other external side effect.

A failed generation is retried after 1 minute and then 5 minutes. After the third failed attempt, the occurrence is recorded as failed. A recurring task then advances to its next calendar occurrence; a one-time task enters the failed state. Each run requests up to 512 output tokens; the actual output and context budget are bounded by the loaded local checkpoint. The worker waits for the local generation to finish instead of abandoning a blocking inference thread on timeout.

When AOI_MODEL_PATH is not loaded, the worker leaves due work pending rather than consuming retry attempts. The task can run after the server is restarted with a valid local AOI checkpoint.

## Execution boundary

The scheduled executor only produces a text result using AOI's local Transformer and local checkpoint. It does not send messages, access Gmail or calendars, browse the web, run operating-system commands, call plugins, or mutate user files. Instructions that need those capabilities are reported as unavailable rather than being represented as completed.

This is a scheduler and local model execution feature, not a generic action automation system. PECP remains the authority boundary for any future operation that can change external state. A future action adapter must go through PECP authorization and explicit consent before it is allowed to execute.

## Browser UI and notifications

Open Scheduled in the AOI sidebar to create, edit, pause, resume, delete, and inspect tasks. Successful results stay in the task record until acknowledged.

The browser UI polls the local server every 10 seconds. Optional browser notifications are emitted for newly observed successful runs when the AOI page is open and the user has granted notification permission. There is no Web Push service or background notification daemon; closing the browser page stops browser-side notifications, but does not stop the scheduler while the AOI server process continues running.

The AOI server must remain running for tasks to execute. If it is stopped, due tasks wait until the server starts again. The scheduler does not install itself as an operating-system service.

## HTTP API

All endpoints are served by the existing loopback-only AOI server:

- GET /api/v1/tasks
- POST /api/v1/tasks
- PATCH /api/v1/tasks/{id}
- POST /api/v1/tasks/{id}/pause
- POST /api/v1/tasks/{id}/resume
- POST /api/v1/tasks/{id}/acknowledge
- DELETE /api/v1/tasks/{id}

One-time example:

    {
      "title": "Study reminder",
      "instructions": "Remind me to review today's notes.",
      "schedule": {
        "kind": "once",
        "at": "2027-01-02T09:00:00+09:00"
      }
    }

Weekly example:

    {
      "title": "Weekly review",
      "instructions": "Prepare a concise weekly review prompt.",
      "schedule": {
        "kind": "recurring",
        "frequency": "weekly",
        "interval": 1,
        "local_time": "18:00",
        "timezone": "Asia/Tokyo",
        "start_date": "2027-01-01",
        "weekdays": [5],
        "day_of_month": null,
        "month": null
      }
    }

Daily schedules require empty weekdays and null day_of_month/month. Monthly schedules require day_of_month and no weekday/month fields. Yearly schedules require both month and day_of_month and no weekday fields. The API rejects malformed dates, unknown time zones, invalid weekdays, impossible yearly month/day combinations, out-of-range intervals, and past one-time schedules.

## Resource and privacy bounds

- 256 saved tasks total; 100 active tasks.
- 4 MiB maximum task-store file.
- 100 Unicode characters per title.
- 12,000 UTF-8 bytes per instruction.
- 24,000 UTF-8 bytes per result.
- 20 run-history records per task.
- Single scheduler worker; one scheduled inference at a time.

Task data is stored locally in JSON under AOI_DATA_DIR. The file is not encrypted by this feature. Only one AOI server process should use a given AOI_DATA_DIR at a time. The server currently binds to loopback only; do not expose its API directly to untrusted networks.
