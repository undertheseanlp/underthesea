"""Create the UVD project in Label Studio.

This runs every time the container starts, and does nothing if the database
already has a project, so annotations in a mounted volume are kept.
"""
import json
import os
import secrets
from pathlib import Path

from label_studio.server import DEFAULT_USERNAME, _apply_database_migrations, _setup_env

FOLDER = Path(__file__).parent


def get_or_create_user():
    from organizations.models import Organization
    from users.models import User

    email = os.environ.get("LABEL_STUDIO_USERNAME") or DEFAULT_USERNAME
    user = User.objects.filter(email=email).first()
    if user is None:
        password = os.environ.get("LABEL_STUDIO_PASSWORD")
        generated = not password
        if generated:
            password = secrets.token_urlsafe(12)
        user = User.objects.create_superuser(email=email, password=password)
        print(f"Created user {email}", flush=True)
        if generated:
            print(f"Generated password: {password}", flush=True)

    organization = Organization.objects.first()
    if organization is None:
        organization = Organization.create_organization(created_by=user, title="Label Studio")
    else:
        organization.add_user(user)
    user.active_organization = organization
    user.save(update_fields=["active_organization"])
    return user


def create_project(user):
    from data_import.serializers import ImportApiSerializer
    from projects.models import Project

    project = Project.objects.create(
        title="UVD",
        description="Underthesea Vietnamese Dictionary",
        label_config=(FOLDER / "label_config.xml").read_text(encoding="utf-8"),
        model_version="UVD",
        show_collab_predictions=True,
        created_by=user,
        organization=user.active_organization,
    )
    tasks = json.loads((FOLDER / "tasks.json").read_text(encoding="utf-8"))
    print(f"Importing {len(tasks)} dictionary entries...", flush=True)
    serializer = ImportApiSerializer(data=tasks, many=True, context={"project": project, "user": user})
    serializer.is_valid(raise_exception=True)
    db_tasks = serializer.save(project_id=project.id)
    project.update_tasks_counters_and_task_states(
        tasks_queryset=db_tasks,
        maximum_annotations_changed=False,
        overlap_cohort_percentage_changed=False,
        tasks_number_changed=True,
        recalculate_stats_counts={
            "task_count": len(db_tasks),
            "annotation_count": 0,
            "prediction_count": len(serializer.db_predictions),
        },
    )
    project.summary.update_data_columns(db_tasks)
    print("Created project UVD", flush=True)


def main():
    _setup_env()
    _apply_database_migrations()

    from django.db import transaction
    from projects.models import Project

    if Project.objects.exists():
        print("Database already has a project, skip importing UVD", flush=True)
        return
    # all or nothing, so an interrupted import is retried at the next start
    with transaction.atomic():
        create_project(get_or_create_user())


if __name__ == "__main__":
    main()
