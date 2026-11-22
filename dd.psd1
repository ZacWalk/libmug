@{
    schema = 1
    project = @{
        name = 'libmug'
        type = 'library'
        'default-target' = 'libmug'
    }
    dependencies = @{ owner = 'dd' }
    build = @{
        'x64-windows' = @{ debug = 'windows-debug'; release = 'windows-release' }
        'x64-linux' = @{ debug = 'linux-debug'; release = 'linux-release' }
    }
    targets = @(
        @{
            id = 'libmug'
            kind = 'library'
            'cmake-target' = 'libmug'
            'test-label' = 'libmug'
            'debug-path' = 'build/{platform}/debug/{libprefix}mug{lib}'
            'release-path' = 'build/{platform}/release/{libprefix}mug{lib}'
        }
    )
}
