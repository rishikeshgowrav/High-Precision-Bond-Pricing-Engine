.PHONY: run ui test bench local data

run:
	docker compose run --rm --build engine

ui:
	docker compose up --build ui

test:
	uv run --frozen pytest

bench:
	uv run --frozen bondengine bench --tiles 250

local:
	uv run --frozen pytest && uv run --frozen bondengine demo

data:
	uv run --frozen python scripts/gen_calendars.py
	uv run --frozen python scripts/gen_data.py
