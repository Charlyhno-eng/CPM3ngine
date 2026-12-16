#define _XOPEN_SOURCE 700
#include "model_preference.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static char *preference_file(const char *directory)
{
    const char *base = getenv("XDG_CONFIG_HOME");
    const char *prefix = "";
    if (!base || base[0] != '/') {
        base = getenv("HOME");
        prefix = "/.config";
    }
    if (!base || base[0] != '/') {
        return NULL;
    }
    const size_t size = strlen(base) + strlen(prefix) + strlen(directory) + sizeof("//model-path");
    char *file = malloc(size);
    if (file) {
        snprintf(file, size, "%s%s/%s/model-path", base, prefix, directory);
    }
    return file;
}

MiniModelPreference mini_model_preference(void)
{
    MiniModelPreference preference = {
        .override = getenv("MINI_MODEL"),
        .file = preference_file("CPM3ngine"),
    };
    FILE *file = preference.file ? fopen(preference.file, "r") : NULL;
    if (!file) {
        char *previous = preference_file("MiniCPM-engine");
        if (previous) {
            file = fopen(previous, "r");
            free(previous);
        }
    }
    if (file) {
        char path[PATH_MAX];
        const size_t length = fread(path, 1, sizeof(path), file);
        if (length && length < sizeof(path) && path[0] == '/' && !ferror(file) &&
                !memchr(path, '\0', length)) {
            path[length] = '\0';
            preference.saved_path = strdup(path);
        }
        fclose(file);
    }
    if (!preference.saved_path) {
        const char *home = getenv("HOME");
        const char suffix[] = "/Documents/Autres/IA-models/MiniCPM5-15B-A2.5B-Q6_K.gguf";
        char path[PATH_MAX];
        if (home && snprintf(path, sizeof(path), "%s%s", home, suffix) < (int)sizeof(path) &&
                access(path, R_OK) == 0) {
            preference.saved_path = strdup(path);
        }
    }
    return preference;
}

const char *mini_preferred_model(const MiniModelPreference *preference)
{
    return preference->override && *preference->override ? preference->override :
           preference->saved_path;
}

bool mini_model_file_readable(const char *path)
{
    struct stat file;
    return stat(path, &file) == 0 && S_ISREG(file.st_mode) && access(path, R_OK) == 0;
}

static bool create_parent_directories(char *path)
{
    for (char *part = path + 1; (part = strchr(part, '/')); ++part) {
        *part = '\0';
        const bool created = mkdir(path, 0700) == 0 || errno == EEXIST;
        *part = '/';
        if (!created) {
            return false;
        }
    }
    return true;
}

bool mini_remember_model(MiniModelPreference *preference, const char *path)
{
    char *absolute_path = realpath(path, NULL);
    if (!absolute_path) {
        return false;
    }
    free(preference->saved_path);
    preference->saved_path = absolute_path;
    preference->override = NULL;

    if (!preference->file || !create_parent_directories(preference->file)) {
        return false;
    }
    const char suffix[] = ".XXXXXX";
    const size_t size = strlen(preference->file) + sizeof(suffix);
    char *temp = malloc(size);
    if (!temp) {
        return false;
    }
    snprintf(temp, size, "%s%s", preference->file, suffix);
    const int fd = mkstemp(temp);
    bool saved = false;
    if (fd >= 0) {
        FILE *file = fdopen(fd, "w");
        if (file) {
            const bool written = fputs(absolute_path, file) != EOF;
            saved = fclose(file) == 0 && written && rename(temp, preference->file) == 0;
        } else {
            close(fd);
        }
        if (!saved) {
            unlink(temp);
        }
    }
    free(temp);
    return saved;
}

void mini_free_model_preference(MiniModelPreference *preference)
{
    free(preference->saved_path);
    free(preference->file);
}
