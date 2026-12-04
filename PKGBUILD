# Maintainer: The-duckling-Group <https://github.com/The-duckling-Group/ducklingAI-Services>
pkgname=ducklingai-services
pkgver=0.1.0
pkgrel=1
pkgdesc="Central local AI management background service for ducklingOS"
arch=('x86_64' 'aarch64')
url="https://github.com/The-duckling-Group/ducklingAI-Services"
license=('GPL-3.0-or-later')
depends=(
    'gcc-libs'
    'glibc'
    'systemd'
)
optdepends=(
    'llama.cpp: Default local inference backend (llama-server)'
    'ollama: Optional alternative local inference backend'
)
makedepends=(
    'cargo'
    'pkgconf'
    'clang'
)
backup=('etc/ducklingai/config.toml')
install="$pkgname.install"
source=("$pkgname-$pkgver.tar.gz::https://github.com/The-duckling-Group/ducklingAI-Services/archive/refs/tags/v$pkgver.tar.gz")
sha256sums=('SKIP')

prepare() {
    cd "$srcdir/ducklingAI-Services-$pkgver"
    export RUSTUP_TOOLCHAIN=stable
    cargo fetch --locked --target "$(rustc -vV | sed -n 's/host: //p')"
}

build() {
    cd "$srcdir/ducklingAI-Services-$pkgver"
    export RUSTUP_TOOLCHAIN=stable
    export CARGO_TARGET_DIR="$srcdir/target"
    cargo build --frozen --release --manifest-path Cargo.toml
}

package() {
    local asset_dir="$srcdir/ducklingAI-Services-$pkgver/assets"

    # Binary
    install -Dm755 "$srcdir/target/release/ducklingai-services" \
        "$pkgdir/usr/bin/ducklingai-services"

    # Default configuration
    install -Dm644 "$asset_dir/config.toml" \
        "$pkgdir/etc/ducklingai/config.toml"

    # systemd unit, sysusers, and tmpfiles
    install -Dm644 "$asset_dir/systemd/ducklingai-services.service" \
        "$pkgdir/usr/lib/systemd/system/ducklingai-services.service"
    install -Dm644 "$asset_dir/systemd/ducklingai-services.sysusers" \
        "$pkgdir/usr/lib/sysusers.d/ducklingai-services.conf"
    install -Dm644 "$asset_dir/systemd/ducklingai-services.tmpfiles" \
        "$pkgdir/usr/lib/tmpfiles.d/ducklingai-services.conf"
}
